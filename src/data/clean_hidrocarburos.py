"""Hydrocarbons data ingestion, validation, and cleaning pipeline.
"""

from pathlib import Path
from typing import Optional
import pandas as pd

from src.config import (
    RAW_HIDROCARBUROS_PATH,
    PROCESSED_HIDROCARBUROS_PATH,
)
from src.utils.helpers import setup_logger

logger = setup_logger("clean_hidrocarburos")


def load_raw_hidrocarburos(filepath: Optional[Path] = None) -> pd.DataFrame:
    """Load raw hydrocarbons dataset handling latin-1 encoding."""
    path = filepath or RAW_HIDROCARBUROS_PATH
    if not path.exists():
        raise FileNotFoundError(
            f"Raw hydrocarbons file not found at: {path}. "
            f"Please place hidrocarburos.csv into {path.parent}."
        )

    logger.info(f"Loading raw hydrocarbons data from: {path}")
    df = pd.read_csv(path, sep=",", encoding="latin-1", low_memory=False)
    logger.info(f"Loaded {len(df):,} rows and {len(df.columns)} columns.")
    return df


def clean_hidrocarburos(df: pd.DataFrame) -> pd.DataFrame:
    """Clean and standardize the hydrocarbons dataset.

    - Parses date index into datetime.
    - Standardizes text columns.
    - Validates missing values and duplicates.
    - Creates temporal helper columns (anio, mes).
    """
    logger.info("Cleaning hydrocarbons dataset...")
    df = df.copy()

    # 1. Parse date index
    df["indice_tiempo"] = pd.to_datetime(df["indice_tiempo"], errors="coerce")
    df = df.dropna(subset=["indice_tiempo"])

    # 2. String standardization
    text_cols = ["indicador", "actividad_producto_nombre", "alcance_nombre", "alcance_tipo"]
    for col in text_cols:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip()

    # 3. Numeric conversion
    df["valor"] = pd.to_numeric(df["valor"], errors="coerce")

    # 4. Temporal columns
    df["anio"] = df["indice_tiempo"].dt.year
    df["mes"] = df["indice_tiempo"].dt.month

    # 5. Composite series label
    df["serie"] = df["indicador"] + " - " + df["actividad_producto_nombre"]

    # 6. Deduplication check
    dups = df.duplicated(subset=["variable_id", "alcance_id", "indice_tiempo"]).sum()
    if dups > 0:
        logger.warning(f"Found {dups} duplicate records. Deduplicating by mean aggregation...")
        df = df.groupby(
            ["variable_id", "alcance_id", "indice_tiempo"], as_index=False
        ).first()

    logger.info(f"Cleaned dataset contains {len(df):,} records.")
    return df


def build_national_wide_table(df: pd.DataFrame) -> pd.DataFrame:
    """Transform panel observations into a single monthly wide table at national level.

    Combines:
    - Venta de combustible (Gas oil & Nafta) sum of provincial sales.
    - Producción de hidrocarburos (Petróleo crudo & Gas natural) at national level.
    - Precios internos.
    """
    logger.info("Building national wide time-series table...")

    # A) Fuels (Venta de combustible: Gas oil y Nafta)
    ventas = df[df["indicador"].str.contains("Venta de combustible", case=False, na=False)]
    ventas_prov = ventas[ventas["alcance_tipo"] == "PROVINCIA"]

    ventas_tot = (
        ventas_prov.groupby(["indice_tiempo", "actividad_producto_nombre"])["valor"]
        .sum()
        .reset_index()
    )

    pivot_ventas = ventas_tot.pivot(
        index="indice_tiempo",
        columns="actividad_producto_nombre",
        values="valor"
    ).rename(columns={
        "Gas oil": "venta_gasoil",
        "Nafta (total)": "venta_nafta",
        "Nafta": "venta_nafta",
    })

    # B) Production (Producción de Petróleo Crudo y Gas Natural)
    prod = df[df["indicador"].str.contains("Producción", case=False, na=False)]
    prod_nac = prod[prod["alcance_tipo"].isin(["ESTADO NACIONAL", "PAIS"])]
    if prod_nac.empty:
        prod_nac = prod.groupby(["indice_tiempo", "actividad_producto_nombre"])["valor"].sum().reset_index()
    else:
        prod_nac = prod_nac.groupby(["indice_tiempo", "actividad_producto_nombre"])["valor"].mean().reset_index()

    pivot_prod = prod_nac.pivot(
        index="indice_tiempo",
        columns="actividad_producto_nombre",
        values="valor"
    ).rename(columns={
        "Petróleo": "produccion_petroleo",
        "Petróleo crudo": "produccion_petroleo",
        "Gas": "produccion_gas",
        "Gas natural": "produccion_gas",
    })

    # C) Prices (Precio interno)
    precios = df[df["indicador"].str.contains("Precio", case=False, na=False)]
    precios_nac = precios.groupby(["indice_tiempo", "actividad_producto_nombre"])["valor"].mean().reset_index()
    pivot_precios = precios_nac.pivot(
        index="indice_tiempo",
        columns="actividad_producto_nombre",
        values="valor"
    ).rename(columns={
        "Gas oil": "precio_gasoil",
        "Nafta (total)": "precio_nafta",
        "Nafta": "precio_nafta",
        "Petróleo crudo": "precio_crudo_interno",
        "Gas natural": "precio_gas_interno",
    })

    # Join wide frames
    tabla_ancha = pivot_ventas.join(pivot_prod, how="outer").join(pivot_precios, how="outer")
    tabla_ancha.columns.name = None
    tabla_ancha = tabla_ancha.sort_index()

    logger.info(f"Constructed national table with shape {tabla_ancha.shape}.")
    return tabla_ancha


def run_pipeline(
    input_path: Optional[Path] = None,
    output_path: Optional[Path] = None,
) -> pd.DataFrame:
    """Execute complete hydrocarbons cleaning and extraction pipeline."""
    out = output_path or PROCESSED_HIDROCARBUROS_PATH
    df_raw = load_raw_hidrocarburos(input_path)
    df_clean = clean_hidrocarburos(df_raw)
    wide_table = build_national_wide_table(df_clean)

    out.parent.mkdir(parents=True, exist_ok=True)
    wide_table.to_csv(out, index=True)
    logger.info(f"Saved processed national hydrocarbons table to: {out}")
    return wide_table


if __name__ == "__main__":
    try:
        run_pipeline()
    except FileNotFoundError as err:
        logger.warning(f"Pipeline initialized but input file missing: {err}")
