"""
UrbanFlow - Model Training Pipeline
Trains Random Forest models for Water Demand Regression and Drought Severity Classification
using the curated Mumbai master dataset.
Computes real evaluation metrics on the held-out test split and saves them for the dashboard.
"""

from pathlib import Path
import json
import pickle
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    mean_absolute_error,
    root_mean_squared_error,
    r2_score,
    mean_absolute_percentage_error,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
)

BASE_DIR = Path(__file__).resolve().parent.parent.parent
DATASET_PATH = BASE_DIR / "segregated_data" / "final_dataset.csv"
if not DATASET_PATH.exists():
    DATASET_PATH = BASE_DIR / "data" / "processed" / "final_dataset.csv"

MODEL_DIR = BASE_DIR / "backend" / "model"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

FEATURE_COLUMNS = [
    "rainfall_mm_month",
    "temperature_c",
    "temp_max_c",
    "temp_min_c",
    "cloud_amount_pct",
    "root_zone_soil_wetness",
    "surface_soil_wetness",
    "wind_speed_m_s",
    "nino34_index",
    "reservoir_storage_pct_best",
    "population",
    "available_water_supply_mld",
]

def main():
    print(f"Loading dataset from: {DATASET_PATH}")
    df = pd.read_csv(DATASET_PATH)

    X = df[FEATURE_COLUMNS]
    # Regression target: total municipal demand in MLD (clean daily municipal unit)
    y_demand = df["total_municipal_demand_mld"]
    # Classification target: drought severity class
    y_drought = df["drought_severity"]

    # Encode drought labels
    label_encoder = LabelEncoder()
    y_drought_encoded = label_encoder.fit_transform(y_drought)

    # Stratified Train/Test Split (75% train, 25% test)
    X_train, X_test, y_dem_train, y_dem_test, y_dr_train, y_dr_test = train_test_split(
        X,
        y_demand,
        y_drought_encoded,
        test_size=0.25,
        random_state=42,
        stratify=y_drought_encoded,
    )

    print(f"Dataset split: {len(X_train)} train rows, {len(X_test)} test rows.")

    # 1. Train Demand Regressor
    print("\nTraining Demand Regressor (Random Forest)...")
    demand_model = RandomForestRegressor(n_estimators=100, random_state=42)
    demand_model.fit(X_train, y_dem_train)
    dem_preds = demand_model.predict(X_test)

    dem_mae = round(float(mean_absolute_error(y_dem_test, dem_preds)), 2)
    dem_rmse = round(float(root_mean_squared_error(y_dem_test, dem_preds)), 2)
    dem_r2 = round(float(r2_score(y_dem_test, dem_preds)), 4)
    dem_mape = round(float(mean_absolute_percentage_error(y_dem_test, dem_preds) * 100), 2)

    print(f"Demand Model Evaluation (Test Set):")
    print(f"  MAE  : {dem_mae} MLD")
    print(f"  RMSE : {dem_rmse} MLD")
    print(f"  R²   : {dem_r2}")
    print(f"  MAPE : {dem_mape}%")

    # 2. Train Drought Classifier
    print("\nTraining Drought Classifier (Balanced Random Forest)...")
    drought_model = RandomForestClassifier(
        n_estimators=100, class_weight="balanced", random_state=42
    )
    drought_model.fit(X_train, y_dr_train)
    dr_preds = drought_model.predict(X_test)

    dr_accuracy = round(float(accuracy_score(y_dr_test, dr_preds) * 100), 1)
    dr_precision = round(float(precision_score(y_dr_test, dr_preds, average="weighted", zero_division=0) * 100), 1)
    dr_recall = round(float(recall_score(y_dr_test, dr_preds, average="weighted", zero_division=0) * 100), 1)
    dr_f1 = round(float(f1_score(y_dr_test, dr_preds, average="weighted", zero_division=0) * 100), 1)

    print("Drought Model Classification Report:")
    report_dict = classification_report(y_dr_test, dr_preds, target_names=label_encoder.classes_, output_dict=True, zero_division=0)
    print(classification_report(y_dr_test, dr_preds, target_names=label_encoder.classes_, zero_division=0))

    # Metrics payload for the application
    metrics_payload = {
        "trained": True,
        "test_sample_size": len(X_test),
        "train_sample_size": len(X_train),
        "demand_model": {
            "model_type": "Random Forest Regressor",
            "target": "total_municipal_demand_mld",
            "target_unit": "MLD",
            "mae": dem_mae,
            "rmse": dem_rmse,
            "r2": dem_r2,
            "mape": dem_mape,
        },
        "drought_model": {
            "model_type": "Random Forest Classifier",
            "target": "drought_severity",
            "classes": list(label_encoder.classes_),
            "accuracy": dr_accuracy,
            "precision": dr_precision,
            "recall": dr_recall,
            "f1_score": dr_f1,
            "per_class": {
                cls: {
                    "precision": round(report_dict[cls]["precision"] * 100, 1),
                    "recall": round(report_dict[cls]["recall"] * 100, 1),
                    "f1_score": round(report_dict[cls]["f1-score"] * 100, 1),
                    "support": report_dict[cls]["support"],
                }
                for cls in label_encoder.classes_ if cls in report_dict
            }
        },
    }

    # Save models, encoder, features, and metrics
    with open(MODEL_DIR / "demand_model.pkl", "wb") as f:
        pickle.dump(demand_model, f)
    with open(MODEL_DIR / "drought_model.pkl", "wb") as f:
        pickle.dump(drought_model, f)
    with open(MODEL_DIR / "drought_label_encoder.pkl", "wb") as f:
        pickle.dump(label_encoder, f)
    with open(MODEL_DIR / "feature_columns.json", "w") as f:
        json.dump(FEATURE_COLUMNS, f, indent=2)
    with open(MODEL_DIR / "model_metrics.json", "w") as f:
        json.dump(metrics_payload, f, indent=2)

    print(f"\nSaved models, encoder, features, and evaluation metrics to: {MODEL_DIR}")

if __name__ == "__main__":
    main()
