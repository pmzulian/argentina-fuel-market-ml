"""Macroeconomic series ingestion, normalization, and filtering pipeline.

Corresponds to Sections 3 & 4 of agents.md.
"""

from pathlib import Path
from typing import List, Optional
import pandas as pd

from src.config import RAW_DATA_DIR, RAW_MACRO_METADATA_PATH, PROCESSED_MACRO_PATH
from src.utils.helpers import setup_logger

logger = setup_logger("clean_macro")

PRIORITY_KEYWORDS = [
    "emae",
    "ipi",
    "isac",
    "cemento",
    "transporte",
    "carga",
    "patentamiento",
    "automotor",
    "electricidad",
    "energia",
    "exportacion",
    "importacion",
    "agro",
    "cosecha",
    # Added for price forecasting: FX and inflation drive internal fuel prices.
    "ipc",
    "tipo_cambio",
    "tipo de cambio",
    "dolar",
]

# petroleo_brent / petroleo_wti exist in the raw catalog but are discontinued
# since 2017-06, so they don't cover the 2024-2026 test window and are not
# included here without a supplementary, up-to-date external source.


def load_raw_macro_series(directory: Optional[Path] = None) -> pd.DataFrame:
    """Load the raw macro dump and enrich observations with series metadata."""
    data_dir = directory or RAW_DATA_DIR
    macro_files = list(data_dir.glob("serie-mensual*.csv"))

    if not macro_files:
        raise FileNotFoundError(
            f"No macroeconomic files matching 'serie-mensual*.csv' found in {data_dir}."
        )

    logger.info(f"Found {len(macro_files)} macroeconomic series files.")
    dfs = []
    for f in sorted(macro_files):
        logger.info(f"Reading {f.name}...")
        try:
            df_part = pd.read_csv(f, sep=",", encoding="utf-8", low_memory=False)
        except UnicodeDecodeError:
            df_part = pd.read_csv(f, sep=",", encoding="latin-1", low_memory=False)
        dfs.append(df_part)

    df_all = pd.concat(dfs, ignore_index=True)
    metadata_path = data_dir / RAW_MACRO_METADATA_PATH.name
    if metadata_path.exists():
        metadata = pd.read_csv(metadata_path, low_memory=False)
        metadata_columns = [
            col
            for col in [
                "serie_id",
                "serie_titulo",
                "dataset_titulo",
                "dataset_tema",
                "dataset_fuente",
            ]
            if col in metadata.columns
        ]
        metadata = metadata[metadata_columns].drop_duplicates("serie_id")
        df_all = df_all.merge(metadata, on="serie_id", how="left")
    else:
        logger.warning(f"Metadata file not found at {metadata_path}; keyword filtering may be limited.")

    logger.info(f"Combined macro series shape: {df_all.shape}")
    return df_all


def clean_macro_series(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize decimal commas, parse dates, and deduplicate macro series."""
    logger.info("Normalizing and deduplicating macroeconomic records...")
    df = df.copy()

    # 1. Parse date
    df["indice_tiempo"] = pd.to_datetime(df["indice_tiempo"], errors="coerce")
    df = df.dropna(subset=["indice_tiempo"])

    if "indice_tiempo_frecuencia" in df.columns:
        df = df[df["indice_tiempo_frecuencia"] == "R/P1M"]

    # 2. Normalize decimal comma to dot and convert to float
    if df["valor"].dtype == object:
        df["valor"] = (
            df["valor"]
            .astype(str)
            .str.replace(",", ".", regex=False)
            .str.strip()
        )
    df["valor"] = pd.to_numeric(df["valor"], errors="coerce")
    df = df.dropna(subset=["valor"])

    # 3. Deduplication by (serie_id, indice_tiempo)
    if "serie_id" in df.columns:
        agg_cols = {"valor": "mean"}
        group_cols = ["serie_id", "indice_tiempo"]
        group_cols.extend(
            col
            for col in ["serie_titulo", "dataset_titulo", "dataset_tema", "dataset_fuente"]
            if col in df.columns
        )
        df = df.groupby(group_cols, as_index=False).agg(agg_cols)

    logger.info(f"Cleaned macro series records: {len(df):,}")
    return df


def filter_priority_series(
    df: pd.DataFrame,
    keywords: Optional[List[str]] = None,
    min_obs: int = 60,
) -> pd.DataFrame:
    """Filter macroeconomic series by priority keywords and minimum observations."""
    logger.info("Filtering series by economic relevance and observation count...")
    kw = keywords or PRIORITY_KEYWORDS

    searchable_cols = [
        col for col in ["serie_titulo", "dataset_titulo", "dataset_tema"] if col in df.columns
    ]
    if not searchable_cols:
        logger.warning("No descriptive series columns present; skipping keyword filtering.")
        filtered = df
    else:
        pattern = "|".join(kw)
        search_text = df[searchable_cols].fillna("").astype(str).agg(" ".join, axis=1)
        filtered = df[search_text.str.contains(pattern, case=False, na=False)].copy()

    # Minimum observation check per series
    if "serie_id" in filtered.columns:
        counts = filtered.groupby("serie_id")["valor"].count()
        valid_ids = counts[counts >= min_obs].index
        filtered = filtered[filtered["serie_id"].isin(valid_ids)]

    logger.info(f"Retained {len(filtered):,} records across {filtered['serie_id'].nunique() if 'serie_id' in filtered.columns else 'N/A'} series.")
    return filtered


def pivot_macro_to_wide(df: pd.DataFrame) -> pd.DataFrame:
    """Pivot long macroeconomic panel into wide format indexed by monthly date."""
    if "serie_titulo" in df.columns and "serie_id" in df.columns:
        df = df.copy()
        df["serie_columna"] = df["serie_titulo"].fillna("") + "__" + df["serie_id"].astype(str)
        col_name = "serie_columna"
    else:
        col_name = "serie_id"

    logger.info(f"Pivoting macroeconomic panel using unique '{col_name}' labels...")
    wide = df.pivot(index="indice_tiempo", columns=col_name, values="valor")
    wide = wide.sort_index()
    logger.info(f"Pivoted wide macroeconomic matrix: {wide.shape}")
    return wide


def run_macro_pipeline(
    input_dir: Optional[Path] = None,
    output_path: Optional[Path] = None,
) -> pd.DataFrame:
    """Execute complete macroeconomic cleaning and pivoting pipeline."""
    out = output_path or PROCESSED_MACRO_PATH
    df_raw = load_raw_macro_series(input_dir)
    df_clean = clean_macro_series(df_raw)
    df_filtered = filter_priority_series(df_clean)
    wide_macro = pivot_macro_to_wide(df_filtered)

    out.parent.mkdir(parents=True, exist_ok=True)
    wide_macro.to_csv(out, index=True)
    logger.info(f"Saved processed macroeconomic matrix to: {out}")
    return wide_macro


if __name__ == "__main__":
    try:
        run_macro_pipeline()
    except FileNotFoundError as err:
        logger.warning(f"Pipeline initialized but input files missing: {err}")
