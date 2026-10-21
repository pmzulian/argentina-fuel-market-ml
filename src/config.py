"""Project configuration and path resolution module."""

from pathlib import Path
from typing import Any, Dict

try:
    import yaml
    HAS_YAML = True
except ImportError:
    HAS_YAML = False

# Resolve Project Root (2 levels up from src/config.py)
PROJECT_ROOT = Path(__file__).resolve().parent.parent

CONFIG_PATH = PROJECT_ROOT / "config" / "config.yaml"


def load_config() -> Dict[str, Any]:
    """Load configuration dictionary from YAML file if available."""
    if HAS_YAML and CONFIG_PATH.exists():
        try:
            with open(CONFIG_PATH, "r", encoding="utf-8") as f:
                return yaml.safe_load(f) or {}
        except Exception:
            pass
    return {}


_config = load_config()

# Standard Directories
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = PROJECT_ROOT / _config.get("paths", {}).get("raw_data_dir", "data/raw")
PROCESSED_DATA_DIR = PROJECT_ROOT / _config.get("paths", {}).get("processed_data_dir", "data/processed")
DATASETS_DIR = PROJECT_ROOT / _config.get("paths", {}).get("datasets_dir", "data/datasets")
MODELS_DIR = PROJECT_ROOT / _config.get("paths", {}).get("models_dir", "models")
REPORTS_DIR = PROJECT_ROOT / _config.get("paths", {}).get("reports_dir", "reports")
FIGURES_DIR = PROJECT_ROOT / _config.get("paths", {}).get("figures_dir", "reports/figures")
METRICS_DIR = PROJECT_ROOT / _config.get("paths", {}).get("metrics_dir", "reports/metrics")

# Ensure required runtime folders exist
for folder in [RAW_DATA_DIR, PROCESSED_DATA_DIR, DATASETS_DIR, MODELS_DIR, REPORTS_DIR, FIGURES_DIR, METRICS_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

# Key Filepaths
RAW_HIDROCARBUROS_PATH = PROJECT_ROOT / _config.get("paths", {}).get("raw_hidrocarburos", "data/raw/hidrocarburos.csv")
RAW_RETAIL_FUEL_PRICES_PATH = PROJECT_ROOT / _config.get("paths", {}).get("raw_retail_fuel_prices", "data/raw/precios-historicos.csv")
RAW_MACRO_METADATA_PATH = PROJECT_ROOT / _config.get("paths", {}).get("raw_macro_metadata", "data/raw/series-tiempo-metadatos.csv")
RAW_CATALOG_PATH = PROJECT_ROOT / _config.get("paths", {}).get("raw_catalog", "data/raw/catalogo_series_mensuales.csv")
RAW_CATALOG_ENRICHED_PATH = PROJECT_ROOT / _config.get("paths", {}).get("raw_catalog_enriched", "data/raw/catalogo_series_mensuales_enriquecido.csv")
PROCESSED_HIDROCARBUROS_PATH = PROJECT_ROOT / _config.get("paths", {}).get("processed_hidrocarburos", "data/processed/hidrocarburos_limpio.csv")
PROCESSED_MACRO_PATH = PROJECT_ROOT / _config.get("paths", {}).get("processed_macro", "data/processed/series_macro_filtradas.csv")
PROCESSED_OIL_PRICES_PATH = PROJECT_ROOT / _config.get("paths", {}).get("processed_oil_prices", "data/processed/precios_petroleo_internacional.csv")
PROCESSED_EXTERNAL_MACRO_PATH = PROJECT_ROOT / _config.get("paths", {}).get("processed_external_macro", "data/processed/indicadores_macro_externos.csv")
PROCESSED_RETAIL_PRICES_PATH = PROJECT_ROOT / _config.get("paths", {}).get("processed_retail_prices", "data/processed/precios_combustibles_minoristas_mensuales.csv")
PROCESSED_RETAIL_GRADE_AUDIT_PATH = PROJECT_ROOT / _config.get("paths", {}).get("processed_retail_grade_audit", "data/processed/precios_minoristas_mensuales_por_grado.csv")
PROCESSED_RETAIL_COVERAGE_AUDIT_PATH = PROJECT_ROOT / _config.get("paths", {}).get("processed_retail_coverage_audit", "data/processed/sensibilidad_cobertura_precios_minoristas.csv")
PROCESSED_RETAIL_QUALITY_AUDIT_PATH = PROJECT_ROOT / _config.get("paths", {}).get("processed_retail_quality_audit", "data/processed/calidad_fuente_precios_minoristas.csv")
RAW_IPC_PATH = PROJECT_ROOT / _config.get("paths", {}).get("raw_ipc", "data/raw/ipc_nacional.csv")
RAW_EXCHANGE_RATE_PATH = PROJECT_ROOT / _config.get("paths", {}).get("raw_exchange_rate", "data/raw/tipo_cambio_mayorista_diario.csv")
MASTER_DATASET_PATH = PROJECT_ROOT / _config.get("paths", {}).get("master_dataset", "data/datasets/dataset_ml_hidrocarburos.csv")
VARIABLE_RANKING_PATH = PROJECT_ROOT / _config.get("paths", {}).get("variable_ranking", "data/processed/ranking_macroeconomico_hidrocarburos.csv")

# Targets & Splits
TARGETS = _config.get("targets", [
    "venta_gasoil",
    "venta_nafta",
    "produccion_petroleo",
    "produccion_gas",
])

# Primary forecasting objective: internal fuel prices.
PRICE_TARGETS = _config.get("price_targets", [
    "precio_gasoil",
    "precio_nafta",
])

FORECAST_HORIZONS = _config.get("forecast_horizons", [1, 3, 6, 12])

SPLITS = _config.get("splits", {
    "train_start": "1993-01-01",
    "train_end": "2020-12-31",
    "val_start": "2021-01-01",
    "val_end": "2023-12-31",
    "test_start": "2024-01-01",
    "test_end": "2026-12-31",
})

RANDOM_SEED = _config.get("project", {}).get("random_seed", 42)
