"""Master dataset builder module.

Integrates cleaned hydrocarbons time-series with exogeneous macroeconomic features into a unified monthly modeling dataset.
"""

from pathlib import Path
from typing import Optional
import pandas as pd

from src.config import (
    PROCESSED_HIDROCARBUROS_PATH,
    PROCESSED_MACRO_PATH,
    PROCESSED_OIL_PRICES_PATH,
    PROCESSED_EXTERNAL_MACRO_PATH,
    PROCESSED_RETAIL_PRICES_PATH,
    RAW_RETAIL_FUEL_PRICES_PATH,
    MASTER_DATASET_PATH,
)
from src.utils.helpers import setup_logger

logger = setup_logger("make_dataset")


def build_master_dataset(
    hydro_path: Optional[Path] = None,
    macro_path: Optional[Path] = None,
    oil_path: Optional[Path] = None,
    output_path: Optional[Path] = None,
    external_macro_path: Optional[Path] = None,
    retail_path: Optional[Path] = None,
) -> pd.DataFrame:
    """Merge hydrocarbons targets, macroeconomic indicators, and international oil
    prices (Brent/WTI, when available), and recent CPI/FX features into a
    single monthly modeling panel.

    Args:
        hydro_path: Path to cleaned hydrocarbons wide CSV.
        macro_path: Path to filtered macroeconomic wide CSV.
        oil_path: Path to the external Brent/WTI monthly CSV (see fetch_external_prices.py).
        external_macro_path: Path to monthly CPI/inflation/FX features
            (see fetch_external_macro.py).
        retail_path: Path to monthly retail fuel-price targets. If omitted and
            the processed file is missing, it is built from the downloaded raw source.
        output_path: Destination path for the master ML dataset.

    Returns:
        Consolidated master DataFrame indexed by datetime.
    """
    h_path = hydro_path or PROCESSED_HIDROCARBUROS_PATH
    m_path = macro_path or PROCESSED_MACRO_PATH
    o_path = oil_path or PROCESSED_OIL_PRICES_PATH
    e_path = external_macro_path or PROCESSED_EXTERNAL_MACRO_PATH
    r_path = retail_path or PROCESSED_RETAIL_PRICES_PATH
    out_path = output_path or MASTER_DATASET_PATH

    if not h_path.exists():
        raise FileNotFoundError(
            f"Processed hydrocarbons file not found at: {h_path}. "
            "Please run clean_hidrocarburos.py first."
        )

    logger.info(f"Loading processed hydrocarbons from {h_path}...")
    df_hydro = pd.read_csv(h_path, index_col=0, parse_dates=True)

    if m_path.exists():
        logger.info(f"Loading processed macroeconomic features from {m_path}...")
        df_macro = pd.read_csv(m_path, index_col=0, parse_dates=True)
        master = df_hydro.join(df_macro, how="left")
    else:
        logger.warning(
            f"Macroeconomic file not found at {m_path}. "
            "Proceeding with hydrocarbons features only."
        )
        master = df_hydro

    if o_path.exists():
        logger.info(f"Loading external Brent/WTI oil prices from {o_path}...")
        df_oil = pd.read_csv(o_path, index_col=0, parse_dates=True)
        master = master.join(df_oil, how="left")
    else:
        logger.warning(
            f"External oil price file not found at {o_path}. "
            "Run fetch_external_prices.py to enable Brent/WTI features."
        )

    if e_path.exists():
        logger.info(f"Loading recent CPI and FX features from {e_path}...")
        df_external_macro = pd.read_csv(e_path, index_col=0, parse_dates=True)
        master = master.join(df_external_macro, how="left")
    else:
        logger.warning(
            f"External CPI/FX file not found at {e_path}. "
            "Run fetch_external_macro.py to enable these features."
        )

    if not r_path.exists():
        if retail_path is not None or not RAW_RETAIL_FUEL_PRICES_PATH.exists():
            raise FileNotFoundError(
                f"Monthly retail fuel-price targets not found at: {r_path}. "
                "Run `python -m src.data.clean_retail_fuel_prices` first."
            )
        from src.data.clean_retail_fuel_prices import build_monthly_retail_prices

        build_monthly_retail_prices(output_path=r_path)

    logger.info(f"Loading monthly retail fuel-price targets from {r_path}...")
    df_retail = pd.read_csv(r_path, index_col=0, parse_dates=True)
    retail_columns = [
        "precio_gasoil",
        "precio_gasoil_stations_observed",
        "precio_gasoil_below_coverage_threshold",
        "precio_nafta",
        "precio_nafta_stations_observed",
        "precio_nafta_below_coverage_threshold",
    ]
    missing_columns = set(retail_columns).difference(df_retail.columns)
    if missing_columns:
        raise ValueError(
            f"Monthly retail file is missing target or coverage columns: {sorted(missing_columns)}. "
            "Regenerate it with `python -m src.data.clean_retail_fuel_prices`."
        )
    # The retail pump-price series are the project's primary price targets.
    master = master.drop(columns=["precio_gasoil", "precio_nafta"], errors="ignore")
    master = master.join(df_retail[retail_columns], how="left")

    master = master.sort_index()
    master.index.name = "fecha"

    out_path.parent.mkdir(parents=True, exist_ok=True)
    master.to_csv(out_path)
    logger.info(f"Master dataset created successfully with shape {master.shape} at: {out_path}")
    return master


if __name__ == "__main__":
    try:
        build_master_dataset()
    except FileNotFoundError as err:
        logger.warning(f"Master dataset construction paused: {err}")
