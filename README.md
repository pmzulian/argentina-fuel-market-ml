# 🛢️ Mercado de Hidrocarburos en Argentina: ML & Time Series Forecasting

[![Python Version](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Scikit-Learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-EB1923?logo=xgboost&logoColor=white)](https://xgboost.readthedocs.io/)
[![LightGBM](https://img.shields.io/badge/LightGBM-268B09?logo=lightgbm&logoColor=white)](https://lightgbm.readthedocs.io/)
[![Jupyter](https://img.shields.io/badge/Jupyter-Lab%20%2F%20Notebook-orange?logo=jupyter)](https://jupyter.org/)
[![Status](https://img.shields.io/badge/Status-In%20Active%20Development-success.svg)]()

> **Exploratory Data Analysis and forecasting research for Argentina's hydrocarbons and retail fuel markets.**
> Combines national hydrocarbons series, station-level retail prices from the Secretaría de Energía, international oil benchmarks, and macroeconomic indicators. The primary forecasting candidates are monthly retail prices kept separate by gasoline/diesel grade; demand and production are secondary tracks.

---

## 📌 Executive Summary & Business Context

The hydrocarbons market in Argentina is a pillar of macroeconomic stability, industrial competitiveness, and fiscal balance. Retail prices vary by product grade, station, location, and date, while demand and upstream production respond to economic activity, regulation, international benchmarks, and seasonal factors. The national hydrocarbons panel does not include pump prices for Nafta or Gas Oil; those observations come from the separate Secretaría de Energía **Precios en Surtidor** historical resource.

The current research workflow is designed to:
1. **Explore** the national/provincial hydrocarbons panel and station-level retail prices without collapsing product grades.
2. **Validate and aggregate** station reports into transparent monthly exploratory series; the current snapshot is an unweighted mean of stations reporting that month, not a sales-volume-weighted market price.
3. **Integrate** these candidates with official macroeconomic indicators and Brent/WTI benchmarks where temporal coverage permits.
4. **Prepare** separate monthly targets per grade with features available at the forecast origin and no contemporaneous leakage.
5. **Benchmark and explain** candidate forecasts against temporal baselines before claiming model improvements or economic drivers.

The grade-level EDA and pilot backtest are exploratory. They do not imply that a production forecasting pipeline or final model has been completed.

---

## 🎯 Forecasting Objectives

The study compares two forecasting tracks. **Retail pump prices by product grade are primary**; fuel demand and hydrocarbon production are secondary. Retail prices are derived from the station-level source and are not columns in `hidrocarburos.csv`.

| Priority | Candidate monthly targets | Definition | Forecast horizons |
| :--- | :--- | :--- | :--- |
| Primary: retail prices | `nafta_super`, `nafta_premium`, `gasoil_grado2`, `gasoil_grado3` | ARS/liter; exploratory unweighted mean of stations reporting that month | 1, 3, 6, and 12 months ahead |
| Secondary: demand and production | `venta_gasoil`, `venta_nafta`, `produccion_petroleo`, `produccion_gas` | National monthly series; sales reconstructed from provinces where needed | 1, 3, 6, and 12 months ahead |

The retail source also includes CNG, which is inspected in the EDA but excluded from liquid-fuel targets. Gasoline and diesel grades remain separate until a documented business rule supports combining them.

### Leakage prevention

At forecast origin `t`, each model predicts its target at `t+h` using only information available at `t`. Historical prices, sales, production, and macroeconomic indicators enter as lagged features (`lag >= 1`); contemporaneous values of these core market series are excluded. This applies symmetrically: price at time `t` cannot be used to predict same-month demand, and same-month demand or production cannot be used to predict price. Future calendar features remain valid because they are known in advance.

This design preserves demand forecasting as a valid Machine Learning problem while making the price forecast the main research question. The two tracks are evaluated separately by target and horizon against time-series baselines.

---

## 🏗️ End-to-End System Architecture

```mermaid
flowchart TD
    subgraph Data_Sources["1. Raw Data Sources"]
        A1["Raw Energy Panel<br/>(hidrocarburos.csv)<br/>fetch_raw_hidrocarburos.py"]
        A2["Macroeconomic Series<br/>(serie-mensual-*.csv)<br/>fetch_raw_macro.py"]
        A3["Metadata Catalog<br/>(series-tiempo-metadatos.csv)<br/>build_series_catalog.py"]
        A4["Retail Pump Prices<br/>(precios-historicos.csv)<br/>fetch_retail_fuel_prices.py"]
        A5["Brent/WTI Monthly Benchmarks<br/>(FRED / IMF)"]
        A6["National CPI + Wholesale FX<br/>(INDEC / BCRA APIs)"]
    end

    subgraph Preprocessing["2. Ingestion & Preprocessing"]
        B1["src.data.clean_hidrocarburos<br/>- Date parsing & typing<br/>- Panel to National Table"]
        B2["src.data.clean_macro<br/>- Decimal normalization (, to .)<br/>- Deduplication & Priority Filter"]
        B3["src.data.make_dataset<br/>- Hydrocarbons + macro + oil + CPI/FX"]
        B4["retail_fuel_prices_eda.ipynb<br/>- Quality checks by station/product<br/>- Exploratory monthly proxy by grade"]
        B5["Exploratory monthly join<br/>- Match dates and report coverage<br/>- Partial overlap only"]
    end

    subgraph Feature_Engineering["3. Feature Engineering & Selection"]
        C1["src.features.calendar<br/>- Month, Quarter, Year<br/>- Cyclical Sin/Cos Encodings"]
        C2["src.features.lags<br/>- Lags (t-1, t-3, t-6, t-12)<br/>- Rolling Means & Stds"]
        C3["src.features.selection<br/>- Lagged Cross-Correlations<br/>- Ranking Matrix (ranking.csv)"]
    end

    subgraph Modeling["4. Model Training & Evaluation"]
        D1["Temporal Split<br/>Train: 1993-2020<br/>Val: 2021-2023<br/>Test: 2024-2026"]
        D2["Statistical Baselines<br/>- Naive Persistence (t-1)<br/>- Seasonal (t-12)<br/>- Rolling Mean"]
        D3["Gradient Boosting<br/>- XGBoost Regressor<br/>- LightGBM Regressor"]
    end

    subgraph Outputs["5. Evaluation & Explainability"]
        E1["Metrics Reporting<br/>MAE, RMSE, MAPE, SMAPE"]
        E2["Model Artifacts<br/>models/modelo_{target}.joblib"]
        E3["SHAP Interpretability<br/>Global Impact & Summary Plots"]
    end

    A1 --> B1
    A2 --> B2
    A3 --> B2
    A4 --> B4
    A5 --> B3
    A6 --> B3
    B1 --> B3
    B2 --> B3
    B3 --> B5
    B4 --> B5
    B5 --> C1
    C1 --> C2
    C2 --> C3
    C3 --> D1
    D1 --> D2
    D1 --> D3
    D2 --> E1
    D3 --> E1
    D3 --> E2
    D3 --> E3
```

---

## 📁 Repository Structure

The project adheres to industry-standard modular Data Science & MLOps conventions (Cookiecutter Data Science extended layout):

```text
hidrocarburos/
│
├── .gitignore                          # Comprehensive ignore rules (data, cache, venv, models)
├── README.md                           # Master project documentation and architecture guide
├── pyproject.toml                      # Modern PEP 517/621 build and package specification
├── requirements.txt                    # Pinned Python package dependencies
│
├── config/                             # Centralized project configuration
│   └── config.yaml                     # Filepaths, targets, time splits, and model parameters
│
├── data/                               # Raw and derived research data
│   ├── raw/                            # Small sources tracked; large macro and retail dumps ignored
│   ├── processed/                      # Cleaned intermediate files and EDA exports
│   └── datasets/                       # Final consolidated modeling tables (dataset_ml_hidrocarburos.csv)
│
├── notebooks/                          # Sequential Jupyter notebooks for research & exploration
│   ├── 01_exploratory_data_analysis.ipynb      # Initial EDA, panel structure, and preliminary findings
│   ├── retail_fuel_prices_eda.ipynb            # Retail-price quality, grade EDA, and pilot backtest
│   ├── 02_macroeconomic_integration.ipynb     # Ingestion and pivoting of 6,000+ macro series
│   ├── 03_feature_engineering_selection.ipynb # Lags, rolling features, and correlational screening
│   └── 04_model_training_forecasting.ipynb    # XGBoost/LightGBM training, baselines, and SHAP
│
├── src/                                # Reusable, production-grade Python package
│   ├── __init__.py                     # Package initialization
│   ├── config.py                       # Dynamic path resolution and config loader
│   │
│   ├── data/                           # Data extraction and cleaning pipelines
│   │   ├── __init__.py
│   │   ├── fetch_raw_hidrocarburos.py  # Downloads hidrocarburos.csv from economia.gob.ar
│   │   ├── fetch_raw_macro.py          # Downloads the macro values dump + metadata (datos.gob.ar)
│   │   ├── fetch_retail_fuel_prices.py # Streams the historical station-level pump-price CSV
│   │   ├── build_series_catalog.py     # Builds the technical + enriched series catalog
│   │   ├── fetch_external_prices.py    # Downloads Brent/WTI monthly prices (FRED/IMF)
│   │   ├── fetch_external_macro.py     # Downloads national CPI and daily wholesale FX (INDEC/BCRA)
│   │   ├── clean_hidrocarburos.py      # Cleans raw energy panel and builds national tables
│   │   ├── clean_macro.py              # Ingests, normalizes, and filters macroeconomic indicators
│   │   └── make_dataset.py             # Joins targets and exogeneous features into master panel
│   │
│   ├── features/                       # Feature engineering and quantitative selection
│   │   ├── __init__.py
│   │   ├── calendar.py                 # Calendar, seasonal, and cyclical trigonometric features
│   │   ├── forecasting.py              # Lagged predictors and leakage-safe forecast matrices
│   │   ├── lags.py                     # Lags (1, 3, 6, 12), rolling statistics, and growth rates
│   │   └── selection.py                # Cross-correlation screening and multi-target ranking
│   │
│   ├── models/                         # Model training, inference, and explainability
│   │   ├── __init__.py
│   │   ├── baseline.py                 # Naive persistence and rolling mean baseline models
│   │   ├── evaluate.py                 # Forecasting metrics: MAE, RMSE, MAPE, SMAPE
│   │   ├── train.py                    # Strict chronological split and Gradient Boosting training
│   │   └── explainability.py           # TreeSHAP feature attributions and global importances
│   │
│   ├── visualization/                  # Charting and reporting utilities
│   │   ├── __init__.py
│   │   └── plots.py                    # Actual vs. Predicted, feature importance, and heatmaps
│   │
│   └── utils/                          # Cross-cutting helper functions
│       ├── __init__.py
│       └── helpers.py                  # Standardized console logging and utilities
│
├── models/                             # Serialized trained model weights (*.joblib / *.pkl)
│
├── reports/                            # Generated outputs and analytical documentation
│   ├── figures/                        # High-resolution publication plots (*.png)
│   └── metrics/                        # Quantitative evaluation summaries and SHAP rankings (*.csv)
```

---

## 🔬 Methodological Highlights

### 1. Data Cleaning & Normalization
* **Hydrocarbons Panel:** Contains **34,928 monthly records** across 14 columns from 1993 to 2026. The composite key `(variable_id, alcance_id, indice_tiempo)` uniquely identifies each entry. National fuel sales are derived by aggregating provincial observations.
* **Macroeconomic Time Series:** Normalizes Latin decimal formats (comma `,` replaced by `.`), eliminates duplicate timestamp entries via mean aggregation, and filters active series with at least 60 continuous observations.

### 3. Retail Price Data and Forecasting Unit
* **Source:** Secretaría de Energía, *Precios en Surtidor - Resolución 314/2016*, downloaded with `python -m src.data.fetch_retail_fuel_prices` to `data/raw/precios-historicos.csv`.
* **Raw grain:** one station/product/price-change report, with separate `Diurno` and `Nocturno` records. It is not a regular daily or monthly panel and is not directly joinable to the national master at row level.
* **Products:** `Nafta (súper) entre 92 y 95 Ron`, `Nafta (premium) de más de 95 Ron`, `Gas Oil Grado 2`, and `Gas Oil Grado 3`; GNC is present but outside the liquid-fuel target scope.
* **Exploratory monthly proxy:** retain the latest daytime price report per station/product/calendar month, then calculate the unweighted mean across stations that reported. Do not carry a station's old price forward when it has no report, and do not describe this proxy as volume weighted.
* **Coverage and quality:** the downloaded file had 3,374,703 reports; valid product histories begin between 2001 and 2004 and continue to September 2026. The EDA identifies out-of-range dates, non-positive prices, conflicting day/night reports, and IQR outliers for review. Coverage varies by month and grade.
* **Scope limitation:** a separate price-and-volume EESS resource supports volume-weighting checks only from 2018 to 2022. The retail monthly proxy overlaps 157 of the 403 months in the current master dataset; metrics therefore use each grade's available sample and do not imply a complete 1993-2026 retail history.

### 4. Feature Engineering & Selection
* **Calendar & Seasonality:** Month, quarter, year, alongside cyclical transformations $\sin(2\pi \cdot m / 12)$ and $\cos(2\pi \cdot m / 12)$ to account for winter natural gas demand spikes and summer vacation travel.
* **Autoregressive & Exogenous Lags:** Lags of order $t-1$, $t-3$, $t-6$, and $t-12$, coupled with rolling statistics (3-month and 12-month rolling means and standard deviations) computed strictly on lagged data to prevent lookahead bias.
* **Quantitative Selection Score:** Exogenous series are screened against all 4 targets across multiple lags:
  $$\text{Composite Score} = \frac{|\rho_{\text{gasoil}}| + |\rho_{\text{nafta}}| + |\rho_{\text{petroleo}}| + |\rho_{\text{gas}}|}{4}$$

### 5. Chronological Train / Validation / Test Splitting
> [!IMPORTANT]
> Standard random k-fold cross-validation or random splits are **strictly prohibited** in time series forecasting to prevent data leakage and autocorrelation contamination.

| Partition | Time Range | Purpose |
| :--- | :--- | :--- |
| **Train** | `1993-01` to `2020-12` | Model fitting on historical economic regimes |
| **Validation** | `2021-01` to `2023-12` | Hyperparameter tuning and feature selection |
| **Test** | `2024-01` to `2026-12` | Out-of-sample out-of-time evaluation |

These calendar cuts apply only where each target has sufficient observations. Retail-price grades start between 2001 and 2004, so their usable training history is shorter; validation and test coverage must be confirmed per product before interpreting scores.

### 6. Forecasting Evaluation Metrics
Models are benchmarked using:
* **MAE (Mean Absolute Error):** Measures average absolute deviation in the target's native unit (for example ARS/liter for retail price, $m^3$ for liquid volumes, or $Mm^3$ for gas).
* **RMSE (Root Mean Squared Error):** Heavily penalizes large forecasting misses.
* **MAPE (Mean Absolute Percentage Error):** Standard percentage discrepancy.
* **SMAPE (Symmetric MAPE):** Robust to near-zero values and scale disparities:
  $$\text{SMAPE} = \frac{100\%}{n} \sum_{t=1}^{n} \frac{|\hat{y}_t - y_t|}{(|\hat{y}_t| + |y_t|) / 2}$$

### 7. Model Explainability (SHAP)
Utilizes **TreeSHAP** to decompose model predictions into individual feature contributions, explaining which macroeconomic indicators (e.g., EMAE, Cement dispatch, Freight volumes) drove specific increases or drops in fuel sales.

---

## 🚀 Getting Started

### Prerequisites
* Python 3.10 or higher.
* Git.

### 1. Clone the Repository
```bash
git clone https://github.com/Energia-Digital/hidrocarburos.git
cd hidrocarburos
```

### 2. Create and Activate Virtual Environment
```bash
# Windows (PowerShell)
python -m venv venv
.\venv\Scripts\Activate.ps1

# Linux / macOS
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies
```bash
# Install core and ML packages
pip install --upgrade pip
pip install -r requirements.txt

# Install the src package in editable mode
pip install -e .
```

### 4. Fetch Raw Data
This repository does **not** commit the two macro values dumps (`serie-mensual-1.csv`, `serie-mensual-2.csv`, ~74 MB combined) or the historical retail-price file (~777 MB). They are reproducible from the official sources with:

```bash
# 1. Hydrocarbons panel (Secretaría de Energía, via Ministerio de Economía)
python -m src.data.fetch_raw_hidrocarburos

# 2. Macroeconomic series bulk dump + metadata (datos.gob.ar Series de Tiempo API)
python -m src.data.fetch_raw_macro

# 3. Technical + enriched series catalog (see "Data Sourcing & Reproducibility" below)
python -m src.data.build_series_catalog

# 4. Historical retail prices for gasoline, diesel, and CNG
python -m src.data.fetch_retail_fuel_prices

# 5. International Brent/WTI oil prices (FRED / IMF)
python -m src.data.fetch_external_prices
```

Government endpoints (`*.gob.ar`, `apis.datos.gob.ar`) sit behind Cloudflare and occasionally fail or time out; each script retries automatically, but re-running the command after a failure usually resolves it.

---

## 📡 Data Sourcing & Reproducibility

| File | Source | Fetch Script | Versioned in Git? |
| :--- | :--- | :--- | :--- |
| `data/raw/hidrocarburos.csv` | [Ministerio de Economía open-data catalog](https://www.economia.gob.ar/catalogo-sspmi/nuevo_dataset/hidrocarburos.csv) (Secretaría de Energía) | `fetch_raw_hidrocarburos.py` | ✅ Yes (5 MB) |
| `data/raw/serie-mensual-1.csv`, `serie-mensual-2.csv` | [datos.gob.ar Series de Tiempo API](https://apis.datos.gob.ar/series/api/dump/series-tiempo-valores-csv.zip) (bulk values dump) | `fetch_raw_macro.py` | ❌ No (~74 MB combined, too heavy for the repo) |
| `data/raw/series-tiempo-metadatos.csv` | [datos.gob.ar Series de Tiempo API](https://apis.datos.gob.ar/series/api/dump/series-tiempo-metadatos.csv) (metadata dump) | `fetch_raw_macro.py` | ✅ Yes |
| `data/raw/catalogo_series_mensuales.csv`, `catalogo_series_mensuales_enriquecido.csv` | Derived from the two files above | `build_series_catalog.py` | ✅ Yes |
| `data/raw/precios-historicos.csv` | [Secretaría de Energía: Precios en Surtidor, Resolution 314/2016](https://datos.energia.gob.ar/dataset/precios-en-surtidor) (historical station-level prices) | `fetch_retail_fuel_prices.py` | ❌ No (~777 MB; regenerate with the script) |
| `data/processed/precios_petroleo_internacional.csv` | [FRED (IMF Primary Commodity Prices)](https://fred.stlouisfed.org/) — `POILBREUSDM`, `POILWTIUSDM` | `fetch_external_prices.py` | ✅ Yes |
| `data/raw/ipc_nacional.csv` | [INDEC CPI National General Index](https://datos.gob.ar/series/148.3_INIVELNAL_DICI_M_26), delivered by Datos Argentina API — `148.3_INIVELNAL_DICI_M_26` | `fetch_external_macro.py` | ❌ No (regenerate with the script) |
| `data/raw/tipo_cambio_mayorista_diario.csv` | [BCRA Statistics API v4](https://www.bcra.gob.ar/apis-banco-central/) — Monetary series 5, wholesale reference rate (ARS/USD) | `fetch_external_macro.py` | ❌ No (regenerate with the script) |
| `data/processed/indicadores_macro_externos.csv` | Monthly national CPI index, month-over-month CPI inflation, and average monthly BCRA wholesale FX | `fetch_external_macro.py` | ❌ No (regenerate with the script) |
| `data/processed/hidrocarburos_limpio.csv` | Cleaned national monthly hydrocarbons series derived from `data/raw/hidrocarburos.csv` | `python -m src.data.clean_hidrocarburos` | ✅ Yes |
| `data/processed/series_macro_filtradas.csv` | Filtered monthly macroeconomic indicators derived from the datos.gob.ar dumps and metadata | `python -m src.data.clean_macro` | ✅ Yes |
| `data/datasets/dataset_ml_hidrocarburos.csv` | Monthly hydrocarbons, macroeconomic, Brent/WTI, CPI, inflation, and wholesale FX master table | `python -m src.data.make_dataset` | ✅ Yes |

### Official CPI and exchange-rate refresh

`src.data.fetch_external_macro` downloads the national CPI general index from
INDEC's monthly series API (Datos Argentina series
`148.3_INIVELNAL_DICI_M_26`) and daily wholesale reference exchange rates from
the BCRA Statistics API v4 (monetary series `5`). It saves the source observations
to `data/raw/ipc_nacional.csv` and `data/raw/tipo_cambio_mayorista_diario.csv`,
then creates `data/processed/indicadores_macro_externos.csv` with:

- `ipc_nivel_general`: monthly national CPI index, base December 2016 = 100.
- `inflacion_mensual_pct`: month-over-month percentage change derived from that index.
- `tipo_cambio_mayorista_promedio_ars_usd`: arithmetic average of daily BCRA values per month.

The CPI history starts in December 2016; the wholesale FX history starts in
March 2002. The API refreshes the available observations through the current
date. The master builder left-joins these features on month and does not discard
earlier hydrocarbon observations. For forecasting, use only lagged values:
monthly CPI is published after its reference month, so contemporaneous CPI
must not be treated as known at that month's forecast origin.

The historical retail-price resource reports station-level price changes in ARS/liter for regular and premium gasoline, diesel grades 2 and 3, and CNG. It contains repeated day/night reporting and some out-of-range dates or non-positive prices; validate these before deriving monthly targets. The current-price CSV is a snapshot, so the downloader uses the separate historical resource.

### From raw dumps to the series catalog

`serie-mensual-1.csv` and `serie-mensual-2.csv` are two size-manageable parts of the complete long-format values dump (`serie_id`, `indice_tiempo`, `valor`, `indice_tiempo_frecuencia`); despite the filenames, the source includes multiple frequencies. `build_series_catalog.py` reproduces the original cataloguing process in two steps:

1. **Technical catalog** (`catalogo_series_mensuales.csv`): groups all observations by `serie_id` and computes coverage metrics — `obs` (observation count), `fecha_min`, `fecha_max`, `freq`, and `origen` (source file). This answers, for every series, how many observations exist, since when, until when, and whether coverage is sufficient for predictive analysis.
2. **Enrichment** (`catalogo_series_mensuales_enriquecido.csv`): left-joins the technical catalog with `series-tiempo-metadatos.csv` on `serie_id`, adding semantic metadata — `serie_titulo`, `serie_unidades`, `serie_descripcion`, `dataset_titulo`, `dataset_tema`, `dataset_fuente`, `serie_indice_inicio`, `serie_indice_final`.

The enriched catalog is what makes it possible to identify relevant macroeconomic indicators, filter out series with insufficient temporal coverage, and understand the economic meaning of each series before selecting features for modeling. The raw dump and catalog preserve all reported frequencies; `clean_macro.py` filters observations to monthly frequency (`R/P1M`) before building the modeling matrix. Priority families evaluated during exploration: economic activity (EMAE), industrial production (IPI), construction (ISAC, cement dispatch), transport (freight, rail, automotive), the automotive sector (registrations), energy (electricity demand), agroindustry (agricultural/livestock/dairy output), and foreign trade (exports/imports).

---

## 💻 Execution Workflow

### A. Running via Jupyter Notebooks
Launch the Jupyter Lab environment:
```bash
jupyter lab
```
Execute the notebooks in sequence:
1. `notebooks/01_exploratory_data_analysis.ipynb` — Comprehensive EDA and dataset profiling.
2. `notebooks/retail_fuel_prices_eda.ipynb` — Retail-price validation, EDA by grade, and pilot temporal backtesting.
3. `notebooks/02_macroeconomic_integration.ipynb` — Audit the master dataset's date range, missingness, and macroeconomic feature coverage; run the CLI data pipelines first.
4. `notebooks/03_feature_engineering_selection.ipynb` — Lag creation and correlation ranking.
5. `notebooks/04_model_training_forecasting.ipynb` — ML model fitting, evaluation, and SHAP analysis.

### B. Running via Command-Line Pipelines
You can also execute individual pipeline stages directly from the terminal:

```bash
# 1. Clean hydrocarbons dataset and generate national wide table
python -m src.data.clean_hidrocarburos

# 2. Ingest and filter macroeconomic series
python -m src.data.clean_macro

# 3. Download international oil, CPI, and exchange-rate series
python -m src.data.fetch_external_prices
python -m src.data.fetch_external_macro

# 4. Construct unified master dataset
python -m src.data.make_dataset

# 5. Train models for all target variables
python -m src.models.train
```

---

## 📊 Exploratory Insights from Phase 1

1. **Panel Integrity:** The current hydrocarbons extraction contains **35,023 monthly records** across 14 columns, spanning 1993–2026, without nulls or exact duplicate rows.
2. **Geographical Concentration:** Fuel sales (Gas Oil and Nafta) exhibit strong provincial concentration (Buenos Aires, Córdoba, and Santa Fe account for over 50% of national consumption).
3. **Distinct Seasonality:**
   * **Nafta** displays prominent seasonal peaks in January and February driven by summer holiday mobility.
   * **Gas Oil** displays peaks aligned with the agro-industrial calendar (cereal harvesting in autumn and planting in spring).
   * **Natural Gas** production experiences sharp winter spikes due to residential heating requirements.
4. **Macroeconomic Sensitivity:** Historical demand co-moves tightly with broader economic activity (EMAE), industrial production (IPI), and cement dispatches (ISAC).
5. **Retail Price Coverage:** The station-level retail source provides four liquid-fuel grades, with valid observations through September 2026; the exploratory monthly series uses the latest daytime report per station/product/month and an unweighted mean over reporting stations.

---

## 🗺️ Project Roadmap & Status

- [x] **Phase 1: Exploratory Data Analysis & Panel Auditing**
  - [x] Profiling 35,023 hydrocarbons panel rows across national and provincial levels.
  - [x] Distribution and seasonality characterization (`notebooks/01_exploratory_data_analysis.ipynb`).
  - [x] Retail-price data quality, grade-level EDA, and exploratory backtesting (`notebooks/retail_fuel_prices_eda.ipynb`).
- [x] **Phase 2: Project Architecture & Pipeline Modularization**
  - [x] Establishment of Cookiecutter / MLOps directory hierarchy (`data/`, `src/`, `config/`, `models/`, `reports/`).
  - [x] Package setup (`pyproject.toml`, `requirements.txt`, `.gitignore`).
  - [x] Implementation of reusable modules for data cleaning, features, baselines, and models.
- [ ] **Phase 3: Macroeconomic Integration & Master Dataset Builder**
  - [ ] Processing and pivoting 6,000+ series from INDEC / CAMMESA.
  - [ ] Cross-correlation lag screening ($t-0$ to $t-12$).
- [ ] **Phase 4: Gradient Boosting Training & Baseline Benchmarking**
  - [ ] Fitting XGBoost and LightGBM models per target.
  - [ ] Chronological backtesting and metrics logging (MAE, RMSE, SMAPE).
- [ ] **Phase 5: Model Explainability & Deployment**
  - [ ] TreeSHAP global and local feature importance reports.
  - [ ] Interactive dashboard or forecasting API.

---

## 📄 License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

---

## 👥 Contributors & Contact

Developed by **Pablo Martín ZULIÁN** as part of the Advanced Analytics & Machine Learning initiative for the Energy Sector in Argentina.
