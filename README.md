# 🛢️ Argentina's hydrocarbons and retail fuel markets: ML & Time Series Forecasting

[![Python Version](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Scikit-Learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-EB1923?logo=xgboost&logoColor=white)](https://xgboost.readthedocs.io/)
[![LightGBM](https://img.shields.io/badge/LightGBM-268B09?logo=lightgbm&logoColor=white)](https://lightgbm.readthedocs.io/)
[![Jupyter](https://img.shields.io/badge/Jupyter-Lab%20%2F%20Notebook-orange?logo=jupyter)](https://jupyter.org/)
[![Status](https://img.shields.io/badge/Status-In%20Active%20Development-success.svg)]()

> **Exploratory Data Analysis, forecasting, and unsupervised learning research for Argentina's hydrocarbons and retail fuel markets.**
> Combines national hydrocarbons series, station-level retail prices from the Secretaría de Energía, international oil benchmarks, and macroeconomic indicators. The primary forecasting targets are monthly median retail prices for gasoline and diesel; grade-level prices are retained for exploration, while demand and production are secondary tracks.

---

## 📌 Executive Summary & Business Context

The hydrocarbons market in Argentina is a pillar of macroeconomic stability, industrial competitiveness, and fiscal balance. Retail prices vary by product grade, station, location, and date, while demand and upstream production respond to economic activity, regulation, international benchmarks, and seasonal factors. The national hydrocarbons panel does not include pump prices for Nafta or Gas Oil; those observations come from the separate Secretaría de Energía **Precios en Surtidor** historical resource.

The current research workflow is designed to:
1. **Explore** the national/provincial hydrocarbons panel and station-level retail prices by product grade.
2. **Validate and aggregate** the latest daytime report per station/product/month into grade-level EDA summaries and family-level monthly median targets.
3. **Integrate** `precio_nafta` and `precio_gasoil` into the master alongside official macroeconomic indicators and Brent/WTI benchmarks where temporal coverage permits.
4. **Prepare** the monthly price targets and secondary market targets with features available at the forecast origin and no contemporaneous leakage.
5. **Benchmark and explain** candidate forecasts against temporal baselines before claiming model improvements or economic drivers.
6. **Explore** whether months have similar sales and international oil-price changes using K-Means, separately from forecasting.

The validation workflow selected ElasticNet for the tested price horizons and evaluated it once on a final Test period. K-Means was assessed separately through temporal validation and stability checks. Neither study provides evidence for an operational forecasting recommendation.

For the complete study, methodology, results and limitations, see the [final report in Spanish](INFORME_FINAL.md). The [reports index](reports/README.md) describes the historical evidence and figures. An interactive retrospective presentation is available in [app/](app/).

---

## 🎯 Forecasting Objectives

The study compares two forecasting tracks. **Monthly retail pump prices for nafta and gasoil are primary**; fuel demand and hydrocarbon production are secondary. Retail prices come from the station-level source and are not columns in `hidrocarburos.csv`.

| Priority | Candidate monthly targets | Definition | Forecast horizons |
| :--- | :--- | :--- | :--- |
| Primary: retail prices | `precio_nafta`, `precio_gasoil` | ARS/liter; unweighted monthly median of latest station/product reports within each fuel family | 1 and 3 months: model selection and evaluation; 6 and 12 months: exploratory only |
| Secondary: demand and production | `venta_gasoil`, `venta_nafta`, `produccion_petroleo`, `produccion_gas` | National monthly series; sales reconstructed from provinces where needed | Exploratory track; no final model selection in the current delivery |

The retail source also includes CNG, which is inspected in the EDA but excluded from liquid-fuel targets. The EDA preserves all four gasoline/diesel grades; the modeling targets aggregate their station/product reports into nafta and gasoil family medians using the rule described under Methodological Highlights.

### Leakage prevention

At forecast origin `t`, each model predicts its target at `t+h` using only information available at `t`. Temporal splits are assigned by the target date `t+h`, so labels cannot cross Train/Validation/Test boundaries. Historical prices, sales, production, and macroeconomic indicators enter as lagged features (`lag >= 1`); contemporaneous values of these core market series are excluded. This applies symmetrically: price at time `t` cannot be used to predict same-month demand, and same-month demand or production cannot be used to predict price. Calendar features describe the target month because they are known in advance.

The current completed regression workflow focuses on retail prices at 1- and 3-month horizons. Six- and twelve-month price forecasts, and the secondary demand/production track, remain exploratory; no final model has been selected for them.

---

## 🏗️ End-to-End System Architecture

```mermaid
flowchart TD
    subgraph Sources["1. Official sources"]
        A1["Hydrocarbons panel"]
        A2["Monthly macro series + metadata"]
        A3["Station-level retail prices"]
        A4["Brent/WTI, CPI and wholesale FX"]
    end

    subgraph Data["2. Cleaning, audits and master"]
        B1["Clean national hydrocarbons panel"]
        B2["Filter monthly macro series"]
        B3["Aggregate latest daytime station/product reports<br/>to family medians and coverage"]
        B4["Build monthly master panel<br/>with price targets and exogenous series"]
        B5["Retail price audit and regression EDA"]
    end

    subgraph Validation["3. Temporal development (target date t+h)"]
        C1["Expanding validation folds<br/>2021–2023"]
        C2["Baseline comparison and incremental feature-set comparison"]
        C3["Small hyperparameter search<br/>h=1 and h=3"]
    end

    subgraph Final["4. Frozen final evaluation"]
        D1["Freeze model, features, coverage rule<br/>and Persistence baseline"]
        D2["Refit on eligible targets through 2023-12"]
        D3["Single Test evaluation<br/>from 2024-01"]
    end

    subgraph Outputs["5. Outputs and limitations"]
        E1["Metrics and aligned predictions"]
        E2["Actual vs. predicted plot"]
        E3["Exploratory conclusion:<br/>no conclusive improvement over Persistence"]
    end

    A1 --> B1
    A2 --> B2
    A3 --> B3
    A4 --> B4
    B1 --> B4
    B2 --> B4
    B3 --> B4
    B3 --> B5
    B4 --> B5
    B4 --> C1
    C1 --> C2
    C2 --> C3
    C3 --> D1
    D1 --> D2
    D2 --> D3
    D3 --> E1
    D3 --> E2
    E1 --> E3
```

---

## 🔬 Methodological Highlights

### 1. Data Cleaning & Normalization
* Hydrocarbon and macroeconomic sources are cleaned and joined monthly; source-specific raw files are not merged at station-level into the master.
* The exact row counts vary with source refreshes. National fuel sales are assembled from provincial observations where required.

### 2. Retail Price Data and Forecasting Unit
* **Source and aggregation:** Secretaría de Energía, *Precios en Surtidor*. For each station/product/month, retain its latest daytime report; calculate an unweighted median across reporting station/product records for the family-level `precio_nafta` and `precio_gasoil`. No stale station prices are carried forward and the target is not volume weighted.
* **Coverage:** the source has four liquid-fuel grades and separate day/night reports. The last refreshed source was audited through 2026-10-17; September 2026 was the last complete month. Reported station coverage falls sharply after mid-2025, which limits representativeness.
* **Modeling filter:** `flag_legacy` excludes labels using the existing coverage flag (80% of the full-calendar mean station count). It is the frozen rule for this evaluation, not an established universal threshold. A separate development-median threshold is diagnostic only.

### 3. Forecast Features and Leakage Prevention
* The completed retail-price workflow tests horizons `h=1` and `h=3`; `h=6` and `h=12` are exploratory.
* For origin `t`, features use the last available target observation at `t-1` or earlier. The compact catalog represents price changes as growth rates and tests exogenous blocks separately. Imputation and scaling are fitted on each training window only.
* Splits and folds are assigned by target date `t+h`, not by origin date. No future coverage counts or flags are predictors.

### 4. Chronological Train / Validation / Test
* **Development training:** target dates through `2020-12`.
* **Temporal validation:** expanding annual folds in 2021–2023. Under the minimum sample rules, 2021 is insufficient for the selected price horizons; 2022 and 2023 provide two usable folds.
* **Final Test:** target dates from `2024-01`. The model and Persistence baseline were frozen before evaluation. The Test has been consumed and must not be used for further model or feature selection.
* With the current coverage filter, the final evaluation contains 23 target pairs per target/horizon, through `2025-11`. A protocol-to-feature alignment issue was identified: the protocol counts 26 Test pairs, while the final feature builder retained 23. This discrepancy is disclosed and the Test result is exploratory.

### 5. Evaluation and Explainability
* Report MAE and RMSE in ARS/liter, plus SMAPE. Compare each forecast against preselected Persistence on the same dates.
* SHAP utilities exist for tree models, but they do not establish causality and were not used to select the final retail-price model.

### 6. Exploratory K-Means
* The unit is a calendar month. The main matrix uses year-over-year changes in gasoil and nafta sales and month-over-month changes in Brent; retail prices were excluded because of limited Train coverage.
* Use complete cases without imputation or automatic outlier removal. Fit scalers and K-Means on Train through 2020; assign 2021–2023 to frozen centroids. PCA is only a visualization of the scaled Train data.
* Compare cluster profiles, sizes, inertia, silhouette and stability across scalers, variables, seeds and expanding windows. Clusters describe retrospective similarity, not causal economic regimes or forecasts; publication timing and source units remain to be verified for predictive use.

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
This repository does **not** commit the two macro values dumps (`serie-mensual-1.csv`, `serie-mensual-2.csv`, ~74 MB combined) or the historical retail-price file (~778 MB). They are reproducible from the official sources with:

```bash
# 1. Hydrocarbons panel (Secretaría de Energía, via Ministerio de Economía)
python -m src.data.fetch_raw_hidrocarburos

# 2. Macroeconomic series bulk dump + metadata (datos.gob.ar Series de Tiempo API)
python -m src.data.fetch_raw_macro

# 3. Technical + enriched series catalog (see "Data Sourcing & Reproducibility" below)
python -m src.data.build_series_catalog

# 4. Historical retail prices for gasoline, diesel, and CNG
python -m src.data.fetch_retail_fuel_prices
python -m src.data.clean_retail_fuel_prices
python -m src.data.audit_retail_fuel_prices
python -m src.visualization.regression_eda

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
| `data/raw/precios-historicos.csv` | [Secretaría de Energía: Precios en Surtidor, Resolution 314/2016](https://datos.energia.gob.ar/dataset/precios-en-surtidor) (historical station-level prices) | `fetch_retail_fuel_prices.py` | ❌ No (~778 MB; regenerate with the script) |
| `data/processed/precios_petroleo_internacional.csv` | [FRED (IMF Primary Commodity Prices)](https://fred.stlouisfed.org/) — `POILBREUSDM`, `POILWTIUSDM` | `fetch_external_prices.py` | ✅ Yes |
| `data/raw/ipc_nacional.csv` | [INDEC CPI National General Index](https://datos.gob.ar/series/148.3_INIVELNAL_DICI_M_26), delivered by Datos Argentina API — `148.3_INIVELNAL_DICI_M_26` | `fetch_external_macro.py` | ❌ No (regenerate with the script) |
| `data/raw/tipo_cambio_mayorista_diario.csv` | [BCRA Statistics API v4](https://www.bcra.gob.ar/apis-banco-central/) — Monetary series 5, wholesale reference rate (ARS/USD) | `fetch_external_macro.py` | ❌ No (regenerate with the script) |
| `data/processed/indicadores_macro_externos.csv` | Monthly national CPI index, month-over-month CPI inflation, and average monthly BCRA wholesale FX | `fetch_external_macro.py` | ❌ No (regenerate with the script) |
| `data/processed/precios_combustibles_minoristas_mensuales.csv` | Monthly family-level median pump prices, station counts, and low-coverage flags | `python -m src.data.clean_retail_fuel_prices` | ❌ No (regenerate from the raw retail file) |
| `data/processed/precios_minoristas_mensuales_por_grado.csv` | Monthly median price and station coverage by fuel grade and family aggregation method | `python -m src.data.audit_retail_fuel_prices` | ❌ No (regenerate from the raw retail file) |
| `data/processed/sensibilidad_cobertura_precios_minoristas.csv` | Eligible month counts at alternative station-coverage thresholds | `python -m src.data.audit_retail_fuel_prices` | ❌ No (regenerate from the raw retail file) |
| `data/processed/calidad_fuente_precios_minoristas.csv` | Source-row, date, price, deduplication, and observed coverage diagnostics | `python -m src.data.audit_retail_fuel_prices` | ❌ No (regenerate from the raw retail file) |
| `data/processed/hidrocarburos_limpio.csv` | Cleaned national monthly hydrocarbons series derived from `data/raw/hidrocarburos.csv` | `python -m src.data.clean_hidrocarburos` | ✅ Yes |
| `data/processed/series_macro_filtradas.csv` | Filtered monthly macroeconomic indicators derived from the datos.gob.ar dumps and metadata | `python -m src.data.clean_macro` | ✅ Yes |
| `data/datasets/dataset_ml_hidrocarburos.csv` | Monthly retail price targets plus hydrocarbons, macroeconomic, Brent/WTI, CPI, inflation, and wholesale FX series | `python -m src.data.make_dataset` | ✅ Yes |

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

The historical retail-price resource reports station-level price changes in ARS/liter for regular and premium gasoline, diesel grades 2 and 3, and CNG. It contains repeated day/night reporting and some out-of-range dates or non-positive prices; validate these before deriving monthly targets. The 2026-10-19 download includes reports through October 17, but October is incomplete; exclude it from complete-month diagnostics until a later refresh. The current-price CSV is a snapshot, so the downloader uses the separate historical resource.

### From raw dumps to the series catalog

`serie-mensual-1.csv` and `serie-mensual-2.csv` are two size-manageable parts of the complete long-format values dump (`serie_id`, `indice_tiempo`, `valor`, `indice_tiempo_frecuencia`); despite the filenames, the source includes multiple frequencies. `build_series_catalog.py` reproduces the original cataloguing process in two steps:

1. **Technical catalog** (`catalogo_series_mensuales.csv`): groups all observations by `serie_id` and computes coverage metrics — `obs` (observation count), `fecha_min`, `fecha_max`, `freq`, and `origen` (source file). This answers, for every series, how many observations exist, since when, until when, and whether coverage is sufficient for predictive analysis.
2. **Enrichment** (`catalogo_series_mensuales_enriquecido.csv`): left-joins the technical catalog with `series-tiempo-metadatos.csv` on `serie_id`, adding semantic metadata — `serie_titulo`, `serie_unidades`, `serie_descripcion`, `dataset_titulo`, `dataset_tema`, `dataset_fuente`, `serie_indice_inicio`, `serie_indice_final`.

The enriched catalog is what makes it possible to identify relevant macroeconomic indicators, filter out series with insufficient temporal coverage, and understand the economic meaning of each series before selecting features for modeling. The raw dump and catalog preserve all reported frequencies; `clean_macro.py` filters observations to monthly frequency (`R/P1M`) before building the modeling matrix. Priority families evaluated during exploration: economic activity (EMAE), industrial production (IPI), construction (ISAC, cement dispatch), transport (freight, rail, automotive), the automotive sector (registrations), energy (electricity demand), agroindustry (agricultural/livestock/dairy output), and foreign trade (exports/imports).

---

## 💻 Execution Workflow

The command-line scripts are the reproducible path for the current retail-price regression. Notebooks 01–03 document earlier exploratory work; Notebook 04 is exploratory and predates the final validation protocol, so do not use its metrics as the final evaluation.

### A. Prepare source data and master

Run the download steps only when refreshing the corresponding source. The retail-price source is large (~778 MB).

```bash
python -m src.data.fetch_raw_hidrocarburos
python -m src.data.clean_hidrocarburos

python -m src.data.fetch_raw_macro
python -m src.data.build_series_catalog
python -m src.data.clean_macro

python -m src.data.fetch_retail_fuel_prices
python -m src.data.clean_retail_fuel_prices
python -m src.data.audit_retail_fuel_prices
python -m src.visualization.regression_eda

python -m src.data.fetch_external_prices
python -m src.data.fetch_external_macro
python -m src.data.make_dataset
```

### B. Run temporal development and model selection

```bash
python -m src.models.temporal_protocol
python -m src.models.baseline_validation
python -m src.models.candidate_validation
python -m src.models.feature_set_comparison
python -m src.models.hyperparameter_search
```

These stages use expanding validation folds; the completed price-model selection is limited to `h=1` and `h=3` with `flag_legacy`. Horizons 6 and 12 are exploratory.

### C. Final evaluation

`python -m src.models.final_evaluation` fits the frozen validation-selected models and evaluates the final Test. **The current Test has already been consumed**; do not use it for further tuning or selection. The script writes the frozen specification, predictions, metrics and chart under `reports/`. It refuses a repeat only when the local `final_test.lock` exists; that lock remains ignored and is not a durable version-control safeguard. Running analyses can overwrite the published snapshots: review changes before committing.

For exploration, launch Jupyter with `jupyter lab`. Use `notebooks/retail_fuel_prices_eda.ipynb` for station/grade EDA. Treat `notebooks/04_model_training_forecasting.ipynb` as historical exploratory material, not as the source of the reported final metrics.

### D. Explore monthly profiles with K-Means

Open [Notebook 05](notebooks/05_unsupervised_kmeans_regimes.ipynb) and run its cells in order. It loads the master through `2023-12`, reproduces the Train comparison and frozen validation, and displays diagnostics. The final regression Test from 2024 onward is not used in this notebook.

The standalone validation and its focused tests can also be run with:

```bash
python -m src.models.kmeans_regime_validation
python -m pytest tests/test_kmeans_regimes.py -q
```

Running the notebook or validation module regenerates K-Means validation artifacts in `data/processed/`. The versioned [Train metrics](data/processed/kmeans_regime_train_metrics.csv), [annual validation metrics](data/processed/kmeans_regime_validation_annual.csv) and [validation assignments](data/processed/kmeans_regime_validation_assignments.csv) record the current experiment; results may change if the master is refreshed.


---

## 📊 Results and Current Evidence

### Supervised forecasting

* The retail-price target is an unweighted monthly median of the latest daytime station/product reports. The source is irregular and station coverage falls sharply from mid-2025.
* Baselines, incremental feature-set comparison and hyperparameter search were run on two usable expanding validation folds (2022 and 2023), using `flag_legacy`; 2021 did not meet the minimum sample requirement.
* ElasticNet with relative price changes improved on Persistence during validation. The held-out Test did not confirm a reliable improvement: the selected model underperformed Persistence for gasoil, while the apparent nafta gains have confidence intervals that include no difference.
* Final Test MAE, in ARS/liter, compares the frozen model and preselected Persistence on the same 23 dates per target/horizon:

  | Target | Horizon | ElasticNet MAE | Persistence MAE | MAE ratio (95% CI) |
  | :--- | ---: | ---: | ---: | :--- |
  | Gasoil | 1 month | 119.0 | 106.4 | 1.12 (0.72–2.23) |
  | Gasoil | 3 months | 223.8 | 206.4 | 1.08 (0.72–2.34) |
  | Nafta | 1 month | 82.4 | 100.6 | 0.82 (0.49–1.57) |
  | Nafta | 3 months | 163.7 | 207.8 | 0.79 (0.51–1.31) |

  Ratios below 1 favor ElasticNet; all intervals include 1. Intervals use a three-month moving-block bootstrap with 2,000 resamples.
* The final test contains 23 pairs per target/horizon through 2025-11. The temporal protocol counts 26 pairs; a feature-builder alignment issue explains the discrepancy. Results are exploratory, not evidence for operational forecasting.
* An earlier exploratory run for sales and production improved over its baseline in 4 of 16 target/horizon combinations. It used a different protocol and does not constitute a final model selection for those targets. Notebook 04 also contains older price results that should not be mixed with the frozen evaluation above.
* The final holdout has already been inspected. Any further model changes require new data or a new untouched evaluation period.

### Unsupervised exploration: K-Means

* The complete matrix contains 312 Train months through 2020 and 36 Validation months in 2021–2023; the initial 24 calendar months lack the required sales history. Standard and robust scalers were fitted on Train only.
* The Train study compared three variable sets, two scalers and `k=1..5`. For the three-variable StandardScaler candidate, `k=3` had silhouette 0.271 and cluster sizes 127/97/88; nafta + Brent had silhouette 0.363 at `k=3`, but describes a narrower feature set. Neither score establishes natural regimes or a clear overall winner.
* Three preselected `k=3` candidates were assigned to 2021–2023 without refitting. In 2021, 75–83% of assignments exceeded the 95th percentile of Train distances to their assigned centroids. Annual cluster shares changed, and the expanding-window adjusted Rand index ranged approximately from 0.759 to 0.967 on common historical months.
* **Conclusion:** coverage supported the experiment, but it did not confirm temporally stable monthly regimes. Seed stability alone does not establish temporal stability; no K-Means labels are recommended for supervised forecasting without a separate, leakage-safe evaluation on new independent data.

---

## 🗺️ Project Roadmap & Status

### Completed for the current regression study
- [x] Refresh and audit the official retail-price source; construct family-level monthly targets and build a master dataset. The audited source and master snapshots have different end dates.
- [x] Perform retail-price EDA and verify selected extreme observations against source reports.
- [x] Define target-date-based expanding validation folds, coverage variants and sample counts.
- [x] Compare Persistence and rolling baselines with Ridge, ElasticNet, Random Forest and XGBoost.
- [x] Run incremental feature-set comparisons and a limited temporal hyperparameter search for price horizons 1 and 3.
- [x] Freeze the validation-selected models and inspect the final holdout once.

### Completed for the unsupervised exploration
- [x] Audit coverage and transformations; select sales changes and Brent for the initial experiment.
- [x] Build complete-case matrices and fit StandardScaler and RobustScaler on Train only.
- [x] Compare K-Means configurations and profiles in Train; use PCA as a visualization rather than the clustering space.
- [x] Evaluate frozen assignments for 2021–2023 and assess sensitivity to seeds, features, scaling and expanding windows.
- [x] Document the exploratory conclusion and reproduce the process in [Notebook 05](notebooks/05_unsupervised_kmeans_regimes.ipynb), without using the final regression Test.

### Remaining before any operational use
- [ ] Fix and test the feature/target coverage alignment issue; the current final evaluation uses 23 pairs per cell while the temporal protocol counts 26.
- [ ] Obtain a new untouched evaluation period or new data before reassessing models; the current Test has already been inspected.
- [ ] Investigate the retail-source coverage decline after mid-2025 and continue the search for independent provincial/regulatory price data.
- [ ] Verify predictor publication timing and source units before a predictive use of K-Means or other contemporaneous indicators; evaluate any cluster-based features separately on a new independent period.
- [ ] Extend the current temporal evaluation to the secondary sales/production targets if they are pursued; previous results remain exploratory. Logistic classification and a bounded decision-tree regressor are proposals, not completed experiments.

The current roadmap is therefore **not fully complete**. Neither the supervised nor the unsupervised results justify an operational model.

---

## 📄 License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

---

## 👥 Contributors & Contact

Developed by **Pablo Martín ZULIÁN** as part of the Advanced Analytics & Machine Learning initiative for the Energy Sector in Argentina.
