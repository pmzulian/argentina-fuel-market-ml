"""Build the technical and enriched series catalog from the raw macro dumps.

Reproduces the "Resumen Ejecutivo de Preparación y Catalogación de Series" steps:

1. Load `serie-mensual-1.csv` / `serie-mensual-2.csv` (long format: serie_id,
   indice_tiempo, valor, indice_tiempo_frecuencia) and compute per-series coverage
   metrics -> `catalogo_series_mensuales.csv` (serie_id, obs, fecha_min, fecha_max,
   freq, origen).
2. Join that catalog with `series-tiempo-metadatos.csv` (serie_id-keyed metadata:
   title, description, units, source dataset) -> `catalogo_series_mensuales_enriquecido.csv`.

See README.md > "Data Sourcing & Reproducibility" for the full narrative.
"""

from pathlib import Path
from typing import Optional
import pandas as pd

from src.config import (
    RAW_DATA_DIR,
    RAW_MACRO_METADATA_PATH,
    RAW_CATALOG_PATH,
    RAW_CATALOG_ENRICHED_PATH,
)
from src.utils.helpers import setup_logger

logger = setup_logger("build_series_catalog")

METADATA_COLUMNS = [
    "serie_id",
    "serie_titulo",
    "serie_unidades",
    "serie_descripcion",
    "dataset_titulo",
    "dataset_tema",
    "dataset_fuente",
    "serie_indice_inicio",
    "serie_indice_final",
]


def _read_csv_any_encoding(path: Path) -> pd.DataFrame:
    try:
        return pd.read_csv(path, encoding="utf-8", low_memory=False)
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding="latin-1", low_memory=False)


def build_series_catalog(
    input_dir: Optional[Path] = None,
    output_path: Optional[Path] = None,
) -> pd.DataFrame:
    """Compute per-series coverage metrics (obs, fecha_min, fecha_max, freq, origen)."""
    in_dir = input_dir or RAW_DATA_DIR
    out = output_path or RAW_CATALOG_PATH
    files = sorted(in_dir.glob("serie-mensual*.csv"))
    if not files:
        raise FileNotFoundError(
            f"No 'serie-mensual*.csv' files found in {in_dir}. Run fetch_raw_macro.py first."
        )

    logger.info(f"Building series catalog from {len(files)} file(s): {[f.name for f in files]}")
    parts = []
    for f in files:
        df_part = _read_csv_any_encoding(f)
        df_part["origen"] = f.name
        parts.append(df_part)
    df_all = pd.concat(parts, ignore_index=True)
    df_all["indice_tiempo"] = pd.to_datetime(df_all["indice_tiempo"], errors="coerce")

    grouped = df_all.groupby("serie_id")
    catalog = grouped.agg(
        obs=("valor", "count"),
        fecha_min=("indice_tiempo", "min"),
        fecha_max=("indice_tiempo", "max"),
        origen=("origen", "first"),
    ).reset_index()

    freq_col = "indice_tiempo_frecuencia"
    if freq_col in df_all.columns:
        freq_map = grouped[freq_col].agg(lambda s: s.mode().iat[0] if not s.mode().empty else None)
        catalog = catalog.merge(freq_map.rename("freq"), on="serie_id", how="left")
    else:
        catalog["freq"] = None

    catalog = catalog[["serie_id", "obs", "fecha_min", "fecha_max", "freq", "origen"]]
    catalog = catalog.sort_values("serie_id").reset_index(drop=True)

    out.parent.mkdir(parents=True, exist_ok=True)
    catalog.to_csv(out, index=False)
    logger.info(f"Saved series catalog ({len(catalog):,} series) to: {out}")
    return catalog


def enrich_series_catalog(
    catalog: Optional[pd.DataFrame] = None,
    metadata_path: Optional[Path] = None,
    output_path: Optional[Path] = None,
) -> pd.DataFrame:
    """Join the technical catalog with series-level metadata (title, units, source)."""
    m_path = metadata_path or RAW_MACRO_METADATA_PATH
    out = output_path or RAW_CATALOG_ENRICHED_PATH

    if catalog is None:
        if not RAW_CATALOG_PATH.exists():
            raise FileNotFoundError(
                f"Catalog not found at {RAW_CATALOG_PATH}. Run build_series_catalog() first."
            )
        catalog = pd.read_csv(RAW_CATALOG_PATH, parse_dates=["fecha_min", "fecha_max"])

    if not m_path.exists():
        raise FileNotFoundError(
            f"Metadata file not found at {m_path}. Run fetch_raw_macro.py first."
        )

    metadata = _read_csv_any_encoding(m_path)
    metadata_cols = [c for c in METADATA_COLUMNS if c in metadata.columns]

    enriched = catalog.merge(metadata[metadata_cols], on="serie_id", how="left")

    out.parent.mkdir(parents=True, exist_ok=True)
    enriched.to_csv(out, index=False)
    logger.info(f"Saved enriched series catalog ({len(enriched):,} series) to: {out}")
    return enriched


def run_pipeline() -> pd.DataFrame:
    """Build the technical catalog, then enrich it with series metadata."""
    catalog = build_series_catalog()
    return enrich_series_catalog(catalog)


if __name__ == "__main__":
    try:
        run_pipeline()
    except FileNotFoundError as err:
        logger.warning(f"Series catalog build paused: {err}")
