"""Fetch recent Argentine CPI and exchange-rate data from official APIs."""

from datetime import date
from pathlib import Path
import time
from typing import Any, Dict, Optional

import pandas as pd
import requests

from src.config import (
    PROCESSED_EXTERNAL_MACRO_PATH,
    RAW_EXCHANGE_RATE_PATH,
    RAW_IPC_PATH,
)
from src.utils.helpers import setup_logger

logger = setup_logger("fetch_external_macro")

DATOS_GOB_API_URL = "https://apis.datos.gob.ar/series/api/series/"
BCRA_API_URL = "https://api.bcra.gob.ar/estadisticas/v4.0/Monetarias/5"
IPC_SERIES_ID = "148.3_INIVELNAL_DICI_M_26"
BCRA_SERIES_ID = 5
IPC_START_DATE = "2016-12-01"
FX_START_DATE = "2002-03-04"
REQUEST_ATTEMPTS = 3
REQUEST_TIMEOUT = 60


def _get_json(url: str, params: Dict[str, str]) -> Dict[str, Any]:
    """Request JSON with retries for transient API/network failures."""
    last_error: Optional[requests.RequestException] = None
    for attempt in range(1, REQUEST_ATTEMPTS + 1):
        try:
            response = requests.get(url, params=params, timeout=REQUEST_TIMEOUT)
            response.raise_for_status()
            payload = response.json()
            if not isinstance(payload, dict):
                raise ValueError(f"Expected a JSON object from {url}.")
            return payload
        except (requests.RequestException, ValueError) as error:
            if isinstance(error, requests.RequestException):
                last_error = error
            logger.warning(
                "Request attempt %s/%s failed for %s: %s",
                attempt,
                REQUEST_ATTEMPTS,
                url,
                error,
            )
            if attempt < REQUEST_ATTEMPTS:
                time.sleep(attempt)

    raise ConnectionError(
        f"Could not retrieve valid JSON from {url} after {REQUEST_ATTEMPTS} attempts."
    ) from last_error


def parse_ipc_response(payload: Dict[str, Any]) -> pd.DataFrame:
    """Convert the Datos Argentina API response into a monthly IPC table."""
    rows = payload.get("data")
    if not isinstance(rows, list) or not rows:
        raise ValueError("The IPC API returned no observations.")

    df = pd.DataFrame(rows, columns=["indice_tiempo", "ipc_nivel_general"])
    df["indice_tiempo"] = pd.to_datetime(df["indice_tiempo"], errors="coerce")
    df["ipc_nivel_general"] = pd.to_numeric(df["ipc_nivel_general"], errors="coerce")
    df = df.dropna(subset=["indice_tiempo", "ipc_nivel_general"])
    df["indice_tiempo"] = df["indice_tiempo"].dt.to_period("M").dt.to_timestamp()
    if df.empty:
        raise ValueError("The IPC API response contains no valid monthly observations.")
    df = df.sort_values("indice_tiempo").drop_duplicates(
        "indice_tiempo", keep="last"
    )
    return df.set_index("indice_tiempo")[["ipc_nivel_general"]]


def parse_bcra_response(payload: Dict[str, Any]) -> pd.DataFrame:
    """Convert one BCRA API response into a daily wholesale FX table."""
    results = payload.get("results")
    if not isinstance(results, list):
        raise ValueError("The BCRA response does not contain a results list.")

    series = next(
        (
            result
            for result in results
            if result.get("idVariable") == BCRA_SERIES_ID
        ),
        None,
    )
    if series is None or not isinstance(series.get("detalle"), list):
        raise ValueError("The BCRA response does not contain wholesale FX observations.")

    df = pd.DataFrame(series["detalle"])
    if not {"fecha", "valor"}.issubset(df.columns) or df.empty:
        raise ValueError("The BCRA response has no daily date/value records.")
    df = df.rename(
        columns={
            "fecha": "fecha",
            "valor": "tipo_cambio_mayorista_ars_usd",
        }
    )
    df["fecha"] = pd.to_datetime(df["fecha"], errors="coerce")
    df["tipo_cambio_mayorista_ars_usd"] = pd.to_numeric(
        df["tipo_cambio_mayorista_ars_usd"], errors="coerce"
    )
    df = df.dropna(subset=["fecha", "tipo_cambio_mayorista_ars_usd"])
    if df.empty:
        raise ValueError("The BCRA response contains no valid daily observations.")
    return df[["fecha", "tipo_cambio_mayorista_ars_usd"]]


def fetch_ipc_series(
    start_date: str = IPC_START_DATE,
    end_date: Optional[str] = None,
) -> pd.DataFrame:
    """Download the monthly national CPI index from INDEC via Datos Argentina."""
    end = end_date or date.today().isoformat()
    payload = _get_json(
        DATOS_GOB_API_URL,
        {
            "ids": IPC_SERIES_ID,
            "start_date": start_date,
            "end_date": end,
            "limit": "1000",
        },
    )
    return parse_ipc_response(payload)


def fetch_bcra_fx_series(
    start_date: str = FX_START_DATE,
    end_date: Optional[str] = None,
) -> pd.DataFrame:
    """Download daily BCRA wholesale FX observations in bounded yearly requests."""
    end = pd.Timestamp(end_date or date.today())
    start = pd.Timestamp(start_date)
    if start > end:
        raise ValueError("The FX start date must not be after the end date.")

    year_ranges = []
    for year in range(start.year, end.year + 1):
        range_start = max(start, pd.Timestamp(year=year, month=1, day=1))
        range_end = min(end, pd.Timestamp(year=year, month=12, day=31))
        year_ranges.append((range_start, range_end))

    frames = []
    for range_start, range_end in year_ranges:
        params = {
            "Desde": range_start.strftime("%Y-%m-%d"),
            "Hasta": range_end.strftime("%Y-%m-%d"),
        }
        logger.info(
            "Fetching BCRA wholesale FX from %s to %s...",
            params["Desde"],
            params["Hasta"],
        )
        payload = _get_json(BCRA_API_URL, params)
        frames.append(parse_bcra_response(payload))

    daily = pd.concat(frames, ignore_index=True)
    daily = daily.drop_duplicates("fecha", keep="last").sort_values("fecha")
    return daily.set_index("fecha")


def build_monthly_macro_features(
    ipc: pd.DataFrame,
    daily_fx: pd.DataFrame,
) -> pd.DataFrame:
    """Calculate monthly inflation and average monthly wholesale exchange rate."""
    if "ipc_nivel_general" not in ipc.columns:
        raise ValueError("IPC input must include 'ipc_nivel_general'.")
    if "tipo_cambio_mayorista_ars_usd" not in daily_fx.columns:
        raise ValueError("FX input must include 'tipo_cambio_mayorista_ars_usd'.")

    ipc_monthly = ipc[["ipc_nivel_general"]].copy()
    ipc_monthly.index = pd.to_datetime(ipc_monthly.index).to_period("M").to_timestamp()
    ipc_monthly = ipc_monthly.groupby(level=0).last().sort_index()
    ipc_monthly["inflacion_mensual_pct"] = (
        ipc_monthly["ipc_nivel_general"].pct_change(fill_method=None) * 100
    )

    fx_daily = daily_fx[["tipo_cambio_mayorista_ars_usd"]].copy()
    fx_daily.index = pd.to_datetime(fx_daily.index)
    fx_monthly = fx_daily.resample("MS").mean()
    fx_monthly = fx_monthly.rename(
        columns={
            "tipo_cambio_mayorista_ars_usd":
                "tipo_cambio_mayorista_promedio_ars_usd"
        }
    )

    monthly = ipc_monthly.join(fx_monthly, how="outer").sort_index()
    monthly.index.name = "indice_tiempo"
    return monthly


def fetch_external_macro_data(
    ipc_path: Optional[Path] = None,
    fx_path: Optional[Path] = None,
    output_path: Optional[Path] = None,
) -> pd.DataFrame:
    """Fetch official CPI/FX source data and save raw and monthly processed files."""
    out_ipc = ipc_path or RAW_IPC_PATH
    out_fx = fx_path or RAW_EXCHANGE_RATE_PATH
    out_monthly = output_path or PROCESSED_EXTERNAL_MACRO_PATH

    ipc = fetch_ipc_series()
    daily_fx = fetch_bcra_fx_series()
    monthly = build_monthly_macro_features(ipc, daily_fx)

    for path in (out_ipc, out_fx, out_monthly):
        path.parent.mkdir(parents=True, exist_ok=True)
    ipc.to_csv(out_ipc, index=True)
    daily_fx.to_csv(out_fx, index=True)
    monthly.to_csv(out_monthly, index=True)

    logger.info(
        "Saved IPC (%s to %s), daily FX (%s to %s), and monthly features to %s.",
        ipc.index.min().date(),
        ipc.index.max().date(),
        daily_fx.index.min().date(),
        daily_fx.index.max().date(),
        out_monthly,
    )
    return monthly


if __name__ == "__main__":
    fetch_external_macro_data()
