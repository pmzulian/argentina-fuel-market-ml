"""Fetch international Brent/WTI crude oil prices from FRED (IMF Primary Commodity Prices).

The local `petroleo_brent`/`petroleo_wti` series bundled in the macro catalog are
discontinued since 2017-06 and don't cover the 2024-2026 test window. This module
pulls the equivalent monthly series (POILBREUSDM, POILWTIUSDM), sourced from the
IMF and published through FRED, which are updated through the present.
"""

from pathlib import Path
from typing import Optional
import pandas as pd

from src.config import PROCESSED_OIL_PRICES_PATH
from src.utils.helpers import setup_logger

logger = setup_logger("fetch_external_prices")

FRED_BASE_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv"
FRED_SERIES = {
    "petroleo_brent_internacional": "POILBREUSDM",
    "petroleo_wti_internacional": "POILWTIUSDM",
}


def fetch_fred_series(series_id: str) -> pd.Series:
    """Download a single monthly FRED series as a datetime-indexed Series."""
    url = f"{FRED_BASE_URL}?id={series_id}"
    df = pd.read_csv(url, parse_dates=["observation_date"])
    series = df.set_index("observation_date")[series_id]
    return pd.to_numeric(series, errors="coerce")


def build_external_oil_prices(output_path: Optional[Path] = None) -> pd.DataFrame:
    """Fetch and merge Brent/WTI monthly international prices (US$/barrel, IMF via FRED)."""
    out = output_path or PROCESSED_OIL_PRICES_PATH

    columns = {}
    for col_name, series_id in FRED_SERIES.items():
        logger.info(f"Fetching {series_id} from FRED...")
        columns[col_name] = fetch_fred_series(series_id)

    df = pd.DataFrame(columns).sort_index()
    df.index.name = "indice_tiempo"

    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out)
    logger.info(f"Saved external oil prices ({df.shape[0]} rows, {df.index.min().date()} to {df.index.max().date()}) to: {out}")
    return df


if __name__ == "__main__":
    try:
        build_external_oil_prices()
    except Exception as err:
        logger.warning(f"External oil price fetch failed: {err}")
