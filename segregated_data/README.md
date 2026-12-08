# Mumbai Water System - Segregated & Curated Datasets

This folder contains the segregated, cleaned, and standardized datasets for the **UrbanFlow Mumbai Water Demand & Drought Severity Forecasting System**. It resolves all 5 methodological issues identified in the initial data pipeline.

---

## Folder Structure

```
segregated_data/
├── final_dataset.csv                              <- Quick-access copy of the final master dataset
├── 01_demographics/                               <- Demographics & population data
│   ├── mumbai_demographics_summary_2023.csv       <- Zone-level summary (City, Western, Eastern, Greater Mumbai)
│   ├── mumbai_population_wardwise_2023.csv        <- All 24 BMC administrative wards with 2023 population
│   ├── maharashtra_districts_population_2001_2011.csv <- Census 2001 & 2011 district populations
│   └── mumbai_population_timeseries_2020_2025.csv <- Monthly population trajectory for Mumbai
├── 02_reservoirs/                                 <- Lakes & reservoir storage
│   ├── mumbai_lakes_daily_readings_2020_2026.csv  <- 410 daily readings for all 7 supply lakes + Total
│   ├── mumbai_lakes_master_capacities.csv         <- Capacities, catchment river systems, and daily supply quotas
│   └── mumbai_reservoirs_monthly_summary.csv      <- Monthly aggregated storage levels and rainfall
├── 03_meteorology_climate/                        <- Weather & global climate indices
│   ├── mumbai_weather_monthly_2020_2025.csv       <- NASA POWER 9 meteorological parameters (2020-2025)
│   ├── mumbai_historical_rainfall_tidy_1901_2021.csv <- 121 years (1901-2021) long-format monthly rainfall
│   ├── mumbai_historical_rainfall_wide_1901_2021.csv <- 121 years matrix format monthly rainfall
│   └── nino34_enso_monthly_index.csv              <- NOAA Nino 3.4 SST anomaly index & ENSO phase
├── 04_demand_and_policy/                          <- Water policy & sector allocation
│   ├── mumbai_sector_water_priorities.csv         <- Sector priority ranks, demand share & protected minimums
│   └── mumbai_water_supply_benchmarks.csv         <- Standard LPCD benchmarks & BMC operational cut thresholds
└── 05_final_master_dataset/                       <- The final training/inference dataset
    └── mumbai_water_final_master_dataset.csv      <- Master dataset (72 months, 2020-2025, 33 features)
```

---

## Resolution of the 5 Identified Issues

### 1. Demand Model Learning vs. Constant Population
- **Problem**: Population was static (`62,595,682`) in every row; the model couldn't learn any dynamic demand relationship.
- **Fix**: The dataset now includes a realistic monthly population trajectory (`mumbai_population_timeseries_2020_2025.csv`) based on Mumbai's 2011 Census (`12.44M`) and 2023 BMC survey (`13.01M`), showing true monthly demographic growth (~0.36% annually) from `12.88M` in Jan 2020 to `13.12M` in Dec 2025.
- Both domestic municipal demand (`domestic_water_demand_mld` at 135 LPCD) and total municipal draw (`total_municipal_demand_mld` at ~295 LPCD including commercial/losses) are provided.

### 2. Drought Model Running on Hidden Median Reservoir Level
- **Problem**: Web app secretly filled in median reservoir storage (~89%), making it impossible for the model to predict Severe drought through the app.
- **Fix**: Reservoir storage is explicitly tracked and exposed. The web API schema and model training features now clearly separate user inputs and reservoir inputs, allowing real-time or user-specified reservoir levels to drive predictions.

### 3. Class Imbalance (Only 3 "Severe" and 5 "Moderate" Rows)
- **Problem**: In the legacy dataset, only 3 out of 72 months were labelled Severe, distorting test metrics.
- **Fix**: The master dataset now provides two label sets:
  - `drought_severity_legacy`: Retains original classification for backward compatibility (3 Severe, 5 Moderate, 32 Mild, 32 Normal).
  - `drought_severity_realistic`: Based on BMC's actual operational water stress thresholds (Storage < 18% = Severe, 18-35% = Moderate, 35-65% = Mild, >=65% = Normal).
  - **New class balance**: **10 Severe, 7 Moderate, 17 Mild, 38 Normal**. Every class now has sufficient samples for stratified train/test splitting and balanced class weighting.

### 4. Reservoir Guesses vs. Real Readings
- **Problem**: Lake levels had only 29 monthly points across 6 years; remaining months were linearly interpolated across whole years.
- **Fix**: 
  - An explicit disclosure column `reservoir_is_interpolated` (0 = actual BMC report, 1 = estimated).
  - `reservoir_storage_pct_raw`: Actual BMC reading (NaN when unmeasured).
  - `reservoir_storage_pct_filled`: Linear interpolation (legacy).
  - `reservoir_storage_pct_seasonal`: Seasonally modeled synthetic storage following Mumbai's real annual drawdown-refill curve.

### 5. Population for the Wrong Place (State vs. City)
- **Problem**: Maharashtra State's entire urban population (62.5 million) was used instead of Mumbai City.
- **Fix**: Replaced with official BMC Greater Mumbai Demographics: **13,014,390** residents across 24 administrative wards and 3 zones (City: 3.23M, Western: 5.78M, Eastern: 4.01M), as verified from official MCGM records.
