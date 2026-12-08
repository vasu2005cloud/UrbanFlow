from pathlib import Path
import os
import json
import math
import pickle

import pandas as pd
from flask import Flask, jsonify, request, send_from_directory


BASE_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = BASE_DIR / "frontend"
MODEL_DIR = Path(os.getenv("URBANFLOW_MODEL_DIR", BASE_DIR / "backend" / "model"))

DATASET_PATH = Path(os.getenv("URBANFLOW_DATASET", BASE_DIR / "segregated_data" / "final_dataset.csv"))
if not DATASET_PATH.exists():
    DATASET_PATH = BASE_DIR / "data" / "processed" / "final_dataset.csv"

SECTOR_CONFIG_PATH = BASE_DIR / "data" / "sector_configuration.json"
if not SECTOR_CONFIG_PATH.exists():
    SECTOR_CONFIG_PATH = BASE_DIR / "data" / "processed" / "sector_configuration.json"

DEMAND_MODEL_PATH  = MODEL_DIR / "demand_model.pkl"
DROUGHT_MODEL_PATH = MODEL_DIR / "drought_model.pkl"
LABEL_ENCODER_PATH = MODEL_DIR / "drought_label_encoder.pkl"
FEATURES_PATH      = MODEL_DIR / "feature_columns.json"
METRICS_PATH       = MODEL_DIR / "model_metrics.json"

# ── User-facing input fields ─────────────────────────────────────────────────
USER_INPUT_FIELDS = [
    "population",
    "rainfall_mm_month",
    "temperature_c",
    "available_water_supply_mld",
]
FIELD_LABELS = {
    "population":                 "Mumbai Population",
    "rainfall_mm_month":          "Rainfall (mm / month)",
    "temperature_c":              "Temperature (°C)",
    "available_water_supply_mld": "Available Water Supply (MLD)",
}
FIELD_HINTS = {
    "population":                 "Current municipal population count",
    "rainfall_mm_month":          "Total monthly rainfall in millimeters",
    "temperature_c":              "Mean monthly ambient temperature in °C",
    "available_water_supply_mld": "Total available water supply for distribution in MLD",
}


app = Flask(__name__)


# ── Configuration loader ───────────────────────────────────────────────────────
def load_sector_configuration() -> list:
    """Load sector priorities, shares, and protection thresholds from config."""
    if not SECTOR_CONFIG_PATH.exists():
        raise FileNotFoundError(f"Sector configuration file not found at: {SECTOR_CONFIG_PATH}")
    with open(SECTOR_CONFIG_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


# ── Model loading ──────────────────────────────────────────────────────────────
def load_models():
    if not DEMAND_MODEL_PATH.exists() or not DROUGHT_MODEL_PATH.exists():
        raise FileNotFoundError("Trained models not found. Please run backend/scripts/train_models.py first.")
    with DEMAND_MODEL_PATH.open("rb")  as f: demand_model  = pickle.load(f)
    with DROUGHT_MODEL_PATH.open("rb") as f: drought_model = pickle.load(f)
    label_encoder = pickle.load(LABEL_ENCODER_PATH.open("rb")) if LABEL_ENCODER_PATH.exists() else None
    return demand_model, drought_model, label_encoder


def get_all_features():
    """Return ordered list of features the models were trained on."""
    if FEATURES_PATH.exists():
        with open(FEATURES_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    demand_model, _, _ = load_models()
    names = getattr(demand_model, "feature_names_in_", None)
    return list(names) if names is not None else []


def load_baseline_values(features):
    """Median of each feature from historical dataset for features not directly provided by user."""
    if not DATASET_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATASET_PATH}")
    dataset = pd.read_csv(DATASET_PATH)
    numeric = dataset[[f for f in features if f in dataset.columns]].apply(pd.to_numeric, errors="coerce")
    baseline = numeric.median().to_dict()
    return {f: float(baseline[f]) for f in features if f in baseline and pd.notna(baseline[f])}


# ── Water allocation calculator ───────────────────────────────────────────────
def compute_allocation(predicted_demand_mld: float, available_mld: float) -> list:
    """
    Priority-based allocation:
    Calculates dynamic sector demands from predicted total demand and configured shares,
    then allocates available water sequentially by priority.
    """
    sectors = load_sector_configuration()
    rows = []
    remaining = available_mld

    for s in sorted(sectors, key=lambda x: x["priority"]):
        # Sector demand derived dynamically from predicted municipal demand
        required = round(predicted_demand_mld * s["demand_share"], 2)
        allocated = round(min(required, max(0.0, remaining)), 2)
        deficit   = round(required - allocated, 2)
        satisf    = round((allocated / required) * 100, 1) if required > 0 else 100.0
        remaining = round(remaining - allocated, 2)

        rows.append({
            "sector":             s["sector"],
            "priority":           s["priority"],
            "required_mld":       required,
            "allocated_mld":      allocated,
            "deficit_mld":        deficit,
            "satisfaction_pct":   satisf,
            "demand_share_pct":   round(s["demand_share"] * 100, 1),
            "min_protection_pct": round(s.get("min_protection", 0.0) * 100, 1),
            "description":        s.get("description", ""),
            "rationale":          s.get("rationale", ""),
        })

    return rows


# ── Routes ─────────────────────────────────────────────────────────────────────
@app.route("/")
def home():
    return send_from_directory(FRONTEND_DIR, "front.html")


@app.route("/schema", methods=["GET"])
def schema():
    try:
        fields = [
            {
                "name":  f,
                "label": FIELD_LABELS.get(f, f.replace("_", " ").title()),
                "hint":  FIELD_HINTS.get(f, ""),
                "type":  "number",
                "step":  "any",
            }
            for f in USER_INPUT_FIELDS
        ]
        return jsonify({"fields": fields})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/predict", methods=["POST"])
def predict():
    try:
        demand_model, drought_model, label_encoder = load_models()
        all_features = get_all_features()
        payload = request.get_json(silent=True) or {}

        # 1. Validate required inputs existence
        missing = [f for f in USER_INPUT_FIELDS if f not in payload or payload[f] is None or str(payload[f]).strip() == ""]
        if missing:
            field_names = [FIELD_LABELS.get(f, f) for f in missing]
            return jsonify({"error": f"Missing required input(s): {', '.join(field_names)}", "missing": missing}), 400

        # 2. Validate numeric values and domain validity
        validated_inputs = {}
        for f in USER_INPUT_FIELDS:
            raw_val = payload[f]
            try:
                num_val = float(raw_val)
            except (TypeError, ValueError):
                return jsonify({"error": f"Field '{FIELD_LABELS.get(f, f)}' must be a valid number.", "field": f}), 400

            if math.isnan(num_val) or math.isinf(num_val):
                return jsonify({"error": f"Field '{FIELD_LABELS.get(f, f)}' cannot be NaN or Infinity.", "field": f}), 400

            # Domain specific validations
            if f == "population" and num_val <= 0:
                return jsonify({"error": "Population must be a positive number greater than 0.", "field": f}), 400
            if f == "rainfall_mm_month" and num_val < 0:
                return jsonify({"error": "Monthly rainfall cannot be negative.", "field": f}), 400
            if f == "temperature_c" and (num_val < -50 or num_val > 65):
                return jsonify({"error": "Temperature must be between -50°C and 65°C.", "field": f}), 400
            if f == "available_water_supply_mld" and num_val < 0:
                return jsonify({"error": "Available water supply cannot be negative.", "field": f}), 400

            validated_inputs[f] = num_val

        # 3. Assemble feature vector starting from dataset medians for unprompted features
        feature_values = load_baseline_values(all_features)
        for f in USER_INPUT_FIELDS:
            feature_values[f] = validated_inputs[f]

        input_df = pd.DataFrame([feature_values], columns=all_features)

        # 4. ML Model Predictions
        demand_pred = float(demand_model.predict(input_df)[0])
        predicted_demand_mld = round(demand_pred, 2)
        total_demand_mld = predicted_demand_mld

        drought_pred_enc = drought_model.predict(input_df)[0]
        drought_label = (
            label_encoder.inverse_transform([drought_pred_enc])[0]
            if label_encoder
            else str(drought_pred_enc)
        )

        # Real drought class probabilities from classifier
        proba = drought_model.predict_proba(input_df)[0]
        proba_dict = {
            label_encoder.classes_[i]: round(float(p) * 100, 1)
            for i, p in enumerate(proba)
        }

        # 5. Dynamic Water Balance (mathematically consistent)
        available_mld = round(validated_inputs["available_water_supply_mld"], 2)
        if predicted_demand_mld > available_mld:
            deficit_mld = round(predicted_demand_mld - available_mld, 2)
            surplus_mld = 0.0
        else:
            deficit_mld = 0.0
            surplus_mld = round(available_mld - predicted_demand_mld, 2)

        # 6. Priority Sector Allocation based on ML demand & available supply
        allocation = compute_allocation(predicted_demand_mld, available_mld)

        return jsonify({
            "predicted_demand_mld":    predicted_demand_mld,
            "drought_severity":        drought_label,
            "drought_probabilities":   proba_dict,
            "available_supply_mld":    available_mld,
            "total_demand_mld":        total_demand_mld,
            "supply_deficit_mld":      deficit_mld,
            "supply_surplus_mld":      surplus_mld,
            "water_allocation":        allocation,
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/historical-data", methods=["GET"])
def historical_data():
    """Returns actual historical records from the curated dataset for frontend charting."""
    try:
        if not DATASET_PATH.exists():
            return jsonify({"error": f"Historical dataset not found at {DATASET_PATH}"}), 404

        df = pd.read_csv(DATASET_PATH)
        records = []
        for _, row in df.iterrows():
            records.append({
                "month":            str(row["month"]),
                "date":             str(row.get("date", "")),
                "demand_mld":       round(float(row["total_municipal_demand_mld"]), 2),
                "supply_mld":       round(float(row["available_water_supply_mld"]), 2),
                "rainfall_mm":      round(float(row["rainfall_mm_month"]), 2),
                "temperature_c":    round(float(row["temperature_c"]), 2),
                "drought_severity": str(row.get("drought_severity", "")),
            })

        return jsonify({
            "status": "ok",
            "records": records,
            "count": len(records),
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/metrics", methods=["GET"])
def metrics():
    """Returns real model evaluation metrics computed on the test set."""
    try:
        if not METRICS_PATH.exists():
            return jsonify({"trained": False, "message": "Model not trained."}), 200

        with open(METRICS_PATH, "r", encoding="utf-8") as f:
            metrics_data = json.load(f)

        return jsonify(metrics_data)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})


if __name__ == "__main__":
    app.run(debug=True)
