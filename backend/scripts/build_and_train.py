"""
UrbanFlow — Full Data Pipeline + Model Training
Adds available_water_supply_mld feature and fixes seasonal drought labelling.
Retrains both models with the updated feature set.
"""

from pathlib import Path
import calendar
import pickle
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, mean_absolute_percentage_error

BASE_DIR = Path(r"c:\Users\vasuk\Desktop\final ty water")
SEGREGATED_DIR = BASE_DIR / "segregated_data"
FINAL_DIR = SEGREGATED_DIR / "05_final_master_dataset"
MODEL_DIR = BASE_DIR / "backend" / "model"

MONTHS = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"]
POWER_NAME_MAP = {
    "PRECTOTCORR": "rainfall_mm_day",
    "T2M": "temperature_c",
    "T2M_MAX": "temp_max_c",
    "T2M_MIN": "temp_min_c",
    "CLOUD_AMT": "cloud_amount_pct",
    "ALLSKY_SFC_UV_INDEX": "uv_index",
    "GWETROOT": "root_zone_soil_wetness",
    "GWETTOP": "surface_soil_wetness",
    "WS2M": "wind_speed_m_s",
}

# BMC Mumbai total reservoir capacity (7 lakes combined)
RESERVOIR_CAPACITY_ML = 1_447_363.0
# BMC nominal total daily supply target (full operation)
BMC_FULL_SUPPLY_MLD = 3_850.0

# ─── Sector Definitions (Loaded dynamically from single source of truth) ────
SECTOR_CONFIG_FILE = BASE_DIR / "data" / "sector_configuration.json"
if not SECTOR_CONFIG_FILE.exists():
    SECTOR_CONFIG_FILE = BASE_DIR / "data" / "processed" / "sector_configuration.json"

import json
with open(SECTOR_CONFIG_FILE, "r", encoding="utf-8") as _f:
    SECTORS = json.load(_f)



def read_power_file(path: Path) -> pd.DataFrame:
    lines = path.read_text(errors="ignore").splitlines()
    start = next(i for i, l in enumerate(lines) if l.strip() == "-END HEADER-") + 1
    df = pd.read_csv(path, skiprows=start)
    month_df = df.melt(
        id_vars=["PARAMETER", "YEAR", "LAT", "LON"],
        value_vars=MONTHS,
        var_name="month_name",
        value_name="value",
    )
    num = {n: i for i, n in enumerate(MONTHS, start=1)}
    month_df["month"] = month_df["month_name"].map(num)
    month_df["date"] = pd.to_datetime(
        month_df["YEAR"].astype(str) + "-" + month_df["month"].astype(str).str.zfill(2) + "-01"
    )
    month_df["value"] = pd.to_numeric(month_df["value"], errors="coerce")
    return month_df.dropna(subset=["value"])[["date", "PARAMETER", "value"]]


def classify_drought(row) -> str:
    """
    Drought label based on seasonal reservoir estimate.
    Linear interpolation is unreliable for drought because all real BMC readings
    happen during monsoon season (July–October) when reservoirs are full, so
    linear interpolation produces optimistically high values for winter/spring.
    The seasonal baseline correctly models the annual drawdown-refill cycle.
    Thresholds follow BMC operational water-cut policy.
    """
    storage_pct = row["reservoir_storage_pct_seasonal"]

    if storage_pct < 18.0:
        return "Severe"
    elif storage_pct < 35.0:
        return "Moderate"
    elif storage_pct < 65.0:
        return "Mild"
    else:
        return "Normal"


def supply_from_drought(drought: str, total_demand_mld: float) -> float:
    """
    Simulate available supply based on BMC water-cut policy for each severity level.
    Normal  → 100% of demand supplied
    Mild    → 92%  (≈5–8% scheduled supply reduction)
    Moderate→ 82%  (≈15–20% cut — BMC declares supply restrictions)
    Severe  → 68%  (≈30% cut — emergency rationing, alternate-day supply)
    """
    ratio = {"Normal": 1.00, "Mild": 0.92, "Moderate": 0.82, "Severe": 0.68}
    return round(total_demand_mld * ratio.get(drought, 1.00), 2)


def build_dataset() -> pd.DataFrame:
    print("Building master dataset ...")

    # Weather
    data_dir = BASE_DIR / "data"
    frames = [read_power_file(p) for p in sorted(data_dir.glob("POWER_Regional_Monthly_2020_2025*.csv"))]
    weather_long = pd.concat(frames, ignore_index=True)
    weather = (
        weather_long.groupby(["date", "PARAMETER"], as_index=False)["value"]
        .mean()
        .pivot(index="date", columns="PARAMETER", values="value")
        .reset_index()
        .rename(columns=POWER_NAME_MAP)
    )
    keep = ["date"] + [c for c in POWER_NAME_MAP.values() if c in weather.columns]
    weather = weather[keep].sort_values("date")
    weather["month"] = weather["date"].dt.strftime("%Y-%m")
    weather["days_in_month"] = weather["date"].dt.days_in_month
    weather["rainfall_mm_month"] = (weather["rainfall_mm_day"] * weather["days_in_month"]).round(2)

    # Population (dynamic monthly, 2011 Census → 2023 BMC benchmark)
    pop_ts = pd.read_csv(SEGREGATED_DIR / "01_demographics" / "mumbai_population_timeseries_2020_2025.csv")

    # ENSO
    nino_df = pd.read_csv(SEGREGATED_DIR / "03_meteorology_climate" / "nino34_enso_monthly_index.csv")
    nino_df["month"] = pd.to_datetime(nino_df["date"]).dt.strftime("%Y-%m")

    # Reservoir
    res_monthly = pd.read_csv(SEGREGATED_DIR / "02_reservoirs" / "mumbai_reservoirs_monthly_summary.csv")
    res_monthly = res_monthly.rename(columns={
        "reservoir_storage_pct_latest": "reservoir_storage_pct_raw",
        "reservoir_storage_ml_latest": "reservoir_storage_ml_raw",
    })

    # Seasonal baseline (derived from actual BMC average readings by month)
    seasonal_pct = {
        1: 65.5, 2: 52.0, 3: 38.5, 4: 25.5, 5: 17.5, 6: 13.5,
        7: 55.0, 8: 91.5, 9: 97.5, 10: 97.5, 11: 91.5, 12: 73.5
    }

    # Merge all
    df = weather.copy()
    df = df.merge(pop_ts[["month", "population"]], on="month", how="left")
    df = df.merge(nino_df[["month", "nino34_index", "enso_phase"]], on="month", how="left")
    df = df.merge(res_monthly[["month", "reservoir_storage_pct_raw", "reservoir_storage_ml_raw"]], on="month", how="left")

    df = df.sort_values("month").reset_index(drop=True)
    df["month_num"] = pd.to_datetime(df["month"] + "-01").dt.month
    df["reservoir_is_interpolated"] = df["reservoir_storage_pct_raw"].isna().astype(int)
    df["reservoir_capacity_ml"] = RESERVOIR_CAPACITY_ML

    # Linear-interpolated reservoir (primary estimate for drought labelling)
    df["reservoir_storage_pct_filled"] = df["reservoir_storage_pct_raw"].interpolate(
        method="linear", limit_direction="both"
    ).round(2)
    df["reservoir_storage_ml_filled"] = (df["reservoir_storage_pct_filled"] / 100 * RESERVOIR_CAPACITY_ML).round(2)

    # Seasonal baseline (for months far from any real reading — disclosure only)
    df["reservoir_storage_pct_seasonal"] = df.apply(
        lambda r: r["reservoir_storage_pct_raw"] if r["reservoir_is_interpolated"] == 0
        else seasonal_pct[r["month_num"]],
        axis=1
    ).round(2)

    # Best estimate used in dataset = linear-filled (most continuous, picks up real low points in 2024-2025)
    df["reservoir_storage_pct_best"] = df["reservoir_storage_pct_filled"]
    df["reservoir_storage_ml_best"] = df["reservoir_storage_ml_filled"]



    # Demand
    df["domestic_water_demand_mld"] = (df["population"] * 135 / 1_000_000).round(2)
    df["domestic_monthly_demand_ml"] = (df["domestic_water_demand_mld"] * df["days_in_month"]).round(2)
    df["total_municipal_demand_mld"] = (df["population"] * 295 / 1_000_000).round(2)
    df["total_monthly_demand_ml"] = (df["total_municipal_demand_mld"] * df["days_in_month"]).round(2)

    # Drought label
    df["drought_severity"] = df.apply(classify_drought, axis=1)

    # ── NEW FEATURE: available_water_supply_mld ──────────────────────────────
    # Simulate BMC actual daily supply based on drought severity and reservoir level
    df["available_water_supply_mld"] = df.apply(
        lambda r: supply_from_drought(r["drought_severity"], r["total_municipal_demand_mld"]),
        axis=1
    )

    # Days of reserve
    df["days_of_water_reserve"] = (df["reservoir_storage_ml_best"] / df["total_municipal_demand_mld"]).round(1)

    # Ordered columns
    col_order = [
        "month", "date", "days_in_month",
        "population",
        "domestic_water_demand_mld", "domestic_monthly_demand_ml",
        "total_municipal_demand_mld", "total_monthly_demand_ml",
        "available_water_supply_mld",
        "rainfall_mm_day", "rainfall_mm_month",
        "temperature_c", "temp_max_c", "temp_min_c",
        "cloud_amount_pct", "uv_index",
        "root_zone_soil_wetness", "surface_soil_wetness", "wind_speed_m_s",
        "nino34_index", "enso_phase",
        "reservoir_storage_pct_raw", "reservoir_storage_ml_raw",
        "reservoir_capacity_ml", "reservoir_is_interpolated",
        "reservoir_storage_pct_filled", "reservoir_storage_ml_filled",
        "reservoir_storage_pct_seasonal",
        "reservoir_storage_pct_best", "reservoir_storage_ml_best",
        "days_of_water_reserve",
        "drought_severity",
    ]
    df = df[[c for c in col_order if c in df.columns]]

    out = FINAL_DIR / "mumbai_water_final_master_dataset.csv"
    df.to_csv(out, index=False)
    # Also update the quick-access copy
    df.to_csv(SEGREGATED_DIR / "final_dataset.csv", index=False)
    # Also update the legacy processed copy
    df.to_csv(BASE_DIR / "data" / "processed" / "final_dataset.csv", index=False)

    print(f"  Saved: {out}  shape={df.shape}")
    print("  Drought distribution:")
    print(df["drought_severity"].value_counts().to_string())
    print("  Available supply range (MLD):", df["available_water_supply_mld"].min(), "–", df["available_water_supply_mld"].max())
    return df


FEATURE_COLUMNS = [
    "rainfall_mm_month",
    "temperature_c",
    "population",
    "available_water_supply_mld",
    # Additional weather features the model can use
    "temp_max_c",
    "temp_min_c",
    "cloud_amount_pct",
    "root_zone_soil_wetness",
    "surface_soil_wetness",
    "wind_speed_m_s",
    "nino34_index",
    "reservoir_storage_pct_best",
]


def train_and_save(df: pd.DataFrame) -> None:
    print("\nTraining models ...")
    X = df[FEATURE_COLUMNS]
    from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score, accuracy_score, precision_score, recall_score, f1_score
    y_demand = df["total_municipal_demand_mld"]   # Municipal demand in MLD
    y_drought = df["drought_severity"]

    le = LabelEncoder()
    y_drought_enc = le.fit_transform(y_drought)

    X_train, X_test, yd_tr, yd_te, ydr_tr, ydr_te = train_test_split(
        X, y_demand, y_drought_enc,
        test_size=0.25, random_state=42, stratify=y_drought_enc
    )

    # Demand regressor
    reg = RandomForestRegressor(n_estimators=200, random_state=42)
    reg.fit(X_train, yd_tr)
    dem_preds = reg.predict(X_test)
    dem_mae = round(float(mean_absolute_error(yd_te, dem_preds)), 2)
    dem_rmse = round(float(root_mean_squared_error(yd_te, dem_preds)), 2)
    dem_r2 = round(float(r2_score(yd_te, dem_preds)), 4)
    dem_mape = round(float(mean_absolute_percentage_error(yd_te, dem_preds) * 100), 2)
    print(f"  Demand MAE: {dem_mae} MLD, RMSE: {dem_rmse} MLD, R2: {dem_r2}, MAPE: {dem_mape}%")

    # Drought classifier
    clf = RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42)
    clf.fit(X_train, ydr_tr)
    preds = clf.predict(X_test)
    dr_acc = round(float(accuracy_score(ydr_te, preds) * 100), 1)
    dr_prec = round(float(precision_score(ydr_te, preds, average="weighted", zero_division=0) * 100), 1)
    dr_rec = round(float(recall_score(ydr_te, preds, average="weighted", zero_division=0) * 100), 1)
    dr_f1 = round(float(f1_score(ydr_te, preds, average="weighted", zero_division=0) * 100), 1)

    present = sorted(set(ydr_te) | set(preds))
    present_names = [le.classes_[i] for i in present]
    print("  Drought Report:")
    report_dict = classification_report(ydr_te, preds, labels=present, target_names=present_names, output_dict=True, zero_division=0)
    print(classification_report(ydr_te, preds, labels=present, target_names=present_names, zero_division=0))

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    with open(MODEL_DIR / "demand_model.pkl", "wb") as f:
        pickle.dump(reg, f)
    with open(MODEL_DIR / "drought_model.pkl", "wb") as f:
        pickle.dump(clf, f)
    with open(MODEL_DIR / "drought_label_encoder.pkl", "wb") as f:
        pickle.dump(le, f)

    # Save feature list for the app
    import json
    with open(MODEL_DIR / "feature_columns.json", "w") as f:
        json.dump(FEATURE_COLUMNS, f, indent=2)

    # Save real test evaluation metrics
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
            "classes": list(le.classes_),
            "accuracy": dr_acc,
            "precision": dr_prec,
            "recall": dr_rec,
            "f1_score": dr_f1,
            "per_class": {
                cls: {
                    "precision": round(report_dict[cls]["precision"] * 100, 1),
                    "recall": round(report_dict[cls]["recall"] * 100, 1),
                    "f1_score": round(report_dict[cls]["f1-score"] * 100, 1),
                    "support": report_dict[cls]["support"],
                }
                for cls in present_names if cls in report_dict
            }
        },
    }
    with open(MODEL_DIR / "model_metrics.json", "w") as f:
        json.dump(metrics_payload, f, indent=2)

    print(f"  Models and evaluation metrics saved to {MODEL_DIR}")


if __name__ == "__main__":
    df = build_dataset()
    train_and_save(df)
    print("\nDone.")
