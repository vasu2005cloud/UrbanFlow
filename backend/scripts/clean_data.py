from pathlib import Path
import calendar

import pandas as pd


PROJECT_DIR = Path(r"C:\Users\vasuk\Desktop\final ty water")
DATA_DIR = PROJECT_DIR / "data"
PROCESSED_DIR = DATA_DIR / "processed"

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


def ensure_output_dir() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


def read_power_file(path: Path) -> pd.DataFrame:
    lines = path.read_text(errors="ignore").splitlines()
    start = next(i for i, line in enumerate(lines) if line.strip() == "-END HEADER-") + 1
    df = pd.read_csv(path, skiprows=start)
    month_df = df.melt(
        id_vars=["PARAMETER", "YEAR", "LAT", "LON"],
        value_vars=MONTHS,
        var_name="month_name",
        value_name="value",
    )
    month_number = {name: i for i, name in enumerate(MONTHS, start=1)}
    month_df["month"] = month_df["month_name"].map(month_number)
    month_df["date"] = pd.to_datetime(
        month_df["YEAR"].astype(str) + "-" + month_df["month"].astype(str).str.zfill(2) + "-01"
    )
    month_df["value"] = pd.to_numeric(month_df["value"], errors="coerce")
    month_df = month_df.dropna(subset=["value"])
    return month_df[["date", "PARAMETER", "value"]]


def clean_weather() -> pd.DataFrame:
    frames = []
    for path in sorted(DATA_DIR.glob("POWER_Regional_Monthly_2020_2025*.csv")):
        frames.append(read_power_file(path))

    weather_long = pd.concat(frames, ignore_index=True)
    weather = (
        weather_long.groupby(["date", "PARAMETER"], as_index=False)["value"]
        .mean()
        .pivot(index="date", columns="PARAMETER", values="value")
        .reset_index()
    )
    weather = weather.rename(columns=POWER_NAME_MAP)
    keep = ["date"] + [col for col in POWER_NAME_MAP.values() if col in weather.columns]
    weather = weather[keep].sort_values("date")
    weather["month"] = weather["date"].dt.strftime("%Y-%m")
    weather = weather[["month", "date"] + [c for c in weather.columns if c not in ["month", "date"]]]
    weather.to_csv(PROCESSED_DIR / "cleaned_weather.csv", index=False)
    return weather


def clean_reservoir() -> pd.DataFrame:
    path = DATA_DIR / "bombay7-levels-2026-09-18.csv"
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    for col in ["pct", "useful_ml", "capacity_ml", "today_rain_mm", "total_rain_mm"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    total = df[df["lake"].str.lower().eq("total")].copy()
    total["month"] = total["date"].dt.to_period("M").astype(str)
    total = total.sort_values("date")
    monthly = total.groupby("month", as_index=False).tail(1).copy()
    monthly = monthly.rename(
        columns={
            "pct": "reservoir_storage_pct",
            "useful_ml": "reservoir_storage_ml",
            "capacity_ml": "reservoir_capacity_ml",
            "today_rain_mm": "reservoir_today_rain_mm",
            "total_rain_mm": "reservoir_total_rain_mm",
        }
    )
    monthly = monthly[
        [
            "month",
            "date",
            "reservoir_storage_pct",
            "reservoir_storage_ml",
            "reservoir_capacity_ml",
            "reservoir_today_rain_mm",
            "reservoir_total_rain_mm",
        ]
    ].sort_values("month")
    monthly.to_csv(PROCESSED_DIR / "cleaned_reservoir.csv", index=False)
    return monthly


def clean_nino34() -> pd.DataFrame:
    path = DATA_DIR / "nino34.long.anom.csv"
    df = pd.read_csv(path)
    df.columns = ["date", "nino34_index"]
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["nino34_index"] = pd.to_numeric(df["nino34_index"], errors="coerce")
    df = df.dropna(subset=["date", "nino34_index"])
    df = df[df["nino34_index"] > -99]
    df["month"] = df["date"].dt.strftime("%Y-%m")

    def phase(value: float) -> str:
        if value >= 0.5:
            return "El Nino"
        if value <= -0.5:
            return "La Nina"
        return "Neutral"

    df["enso_phase"] = df["nino34_index"].apply(phase)
    df = df[["month", "date", "nino34_index", "enso_phase"]].sort_values("date")
    df.to_csv(PROCESSED_DIR / "cleaned_nino34.csv", index=False)
    return df


def clean_population() -> pd.DataFrame:
    path = DATA_DIR / "2011-IndiaState-0000.xlsx"
    df = pd.read_excel(path, sheet_name="Data", usecols=["Level", "Name", "TRU", "TOT_P"])
    row = df[
        (df["Level"].astype(str).str.upper() == "STATE")
        & (df["Name"].astype(str).str.upper() == "MAHARASHTRA")
        & (df["TRU"].astype(str).str.upper() == "URBAN")
    ].iloc[0]
    population_2011 = int(row["TOT_P"])
    growth_rate = 0.015
    estimated_population_2025 = int(round(population_2011 * ((1 + growth_rate) ** (2025 - 2011))))
    population = pd.DataFrame(
        [
            {
                "region": "Maharashtra Urban",
                "population_2011": population_2011,
                "assumed_annual_growth_rate": growth_rate,
                "estimated_population_2025": estimated_population_2025,
                "source_note": "2011 census state urban population. Mumbai-specific population was not present in the supplied file.",
            }
        ]
    )
    population.to_csv(PROCESSED_DIR / "cleaned_population.csv", index=False)
    return population


def make_sector_priority() -> None:
    sectors = pd.DataFrame(
        [
            {"sector": "Hospitals", "priority": 5, "demand_share": 0.15, "minimum_supply_share": 0.90},
            {"sector": "Residential", "priority": 4, "demand_share": 0.60, "minimum_supply_share": 0.75},
            {"sector": "Emergency Services", "priority": 4, "demand_share": 0.05, "minimum_supply_share": 0.85},
            {"sector": "Industry", "priority": 2, "demand_share": 0.15, "minimum_supply_share": 0.40},
            {"sector": "Parks and Non-essential", "priority": 1, "demand_share": 0.05, "minimum_supply_share": 0.10},
        ]
    )
    sectors.to_csv(PROCESSED_DIR / "sector_priority.csv", index=False)


def drought_severity(row: pd.Series) -> str:
    shortage_ratio = row["storage_gap_ratio"]
    storage_pct = row["reservoir_storage_pct_filled"]
    rainfall = row.get("rainfall_mm_month", pd.NA)

    if pd.isna(storage_pct):
        return "Unknown"
    if shortage_ratio >= 0.30 or storage_pct < 25:
        return "Severe"
    if shortage_ratio >= 0.15 or storage_pct < 45:
        return "Moderate"
    if shortage_ratio > 0 or storage_pct < 65 or (pd.notna(rainfall) and rainfall < 20):
        return "Mild"
    return "Normal"


def make_final_dataset(weather: pd.DataFrame, reservoir: pd.DataFrame, nino: pd.DataFrame, population: pd.DataFrame) -> pd.DataFrame:
    final = weather.merge(nino[["month", "nino34_index", "enso_phase"]], on="month", how="left")
    final = final.merge(
        reservoir[
            [
                "month",
                "reservoir_storage_pct",
                "reservoir_storage_ml",
                "reservoir_capacity_ml",
                "reservoir_total_rain_mm",
            ]
        ],
        on="month",
        how="left",
    )

    final = final.sort_values("date")
    for col in ["reservoir_storage_pct", "reservoir_storage_ml", "reservoir_capacity_ml"]:
        final[f"{col}_filled"] = final[col].interpolate(limit_direction="both")

    pop = int(population.loc[0, "estimated_population_2025"])
    final["population"] = pop
    final["days_in_month"] = final["date"].dt.month.apply(lambda m: calendar.monthrange(2025, m)[1])
    final["water_demand_ml_per_day"] = final["population"] * 135 / 1_000_000
    final["monthly_water_demand_ml"] = final["water_demand_ml_per_day"] * final["days_in_month"]

    if "rainfall_mm_day" in final.columns:
        final["rainfall_mm_month"] = final["rainfall_mm_day"] * final["days_in_month"]

    final["storage_gap_ml"] = final["monthly_water_demand_ml"] - final["reservoir_storage_ml_filled"]
    final["storage_gap_ml"] = final["storage_gap_ml"].clip(lower=0)
    final["storage_gap_ratio"] = final["storage_gap_ml"] / final["monthly_water_demand_ml"]
    final["drought_severity"] = final.apply(drought_severity, axis=1)
    final["region"] = "Maharashtra Urban using Mumbai reservoir proxy"

    ordered = [
        "month",
        "date",
        "region",
        "rainfall_mm_day",
        "rainfall_mm_month",
        "temperature_c",
        "temp_max_c",
        "temp_min_c",
        "cloud_amount_pct",
        "uv_index",
        "root_zone_soil_wetness",
        "surface_soil_wetness",
        "wind_speed_m_s",
        "nino34_index",
        "enso_phase",
        "reservoir_storage_pct",
        "reservoir_storage_ml",
        "reservoir_capacity_ml",
        "reservoir_storage_pct_filled",
        "reservoir_storage_ml_filled",
        "population",
        "water_demand_ml_per_day",
        "monthly_water_demand_ml",
        "storage_gap_ml",
        "storage_gap_ratio",
        "drought_severity",
    ]
    ordered = [col for col in ordered if col in final.columns]
    final = final[ordered].round(4)
    final.to_csv(PROCESSED_DIR / "final_dataset.csv", index=False)
    return final


def main() -> None:
    ensure_output_dir()
    weather = clean_weather()
    reservoir = clean_reservoir()
    nino = clean_nino34()
    population = clean_population()
    make_sector_priority()
    final = make_final_dataset(weather, reservoir, nino, population)
    print(f"Created cleaned files in: {PROCESSED_DIR}")
    print(f"Final dataset rows: {len(final)}")
    print(f"Final dataset columns: {', '.join(final.columns)}")


if __name__ == "__main__":
    main()
