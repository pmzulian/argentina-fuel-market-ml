"""Explicit feature catalog for price regression, grouped for incremental comparison.

Every feature at forecast origin t uses only observations dated t-1 or earlier
(`shift(1)`), so the horizon never leaks the future target. Series are expressed as
growth rates (stationary) rather than nominal levels; calendar features describe the
target month t+h, which is known in advance. Missing values are left as NaN and
imputed inside each training window by the model pipeline.

Availability caveat: monthly CPI and sector indices are published with a delay; using
their t-1 value assumes the publication precedes the origin, which is plausible for
the CPI (mid-month release) but is not verified for the other series.
"""

from typing import Dict, List

import numpy as np
import pandas as pd

GROWTH_WINDOWS = (1, 3, 6, 12)

EXOGENOUS_SERIES = {
    "oil": ["petroleo_brent_internacional", "petroleo_wti_internacional"],
    "macro": [
        "ipc_nivel_general",
        "tipo_cambio_mayorista_promedio_ars_usd",
    ],
    "internal_prices": ["precio_gas_interno", "precio_crudo_interno"],
    "activity": ["venta_gasoil", "venta_nafta", "produccion_petroleo", "produccion_gas"],
}

# Order is fixed before looking at any result: simplest first.
NESTED_SETS = (
    ("propio",),
    ("propio", "otro_combustible"),
    ("propio", "otro_combustible", "calendario"),
    ("propio", "otro_combustible", "calendario", "petroleo"),
    ("propio", "otro_combustible", "calendario", "petroleo", "macro"),
    ("propio", "otro_combustible", "calendario", "petroleo", "macro", "precios_internos"),
    (
        "propio", "otro_combustible", "calendario", "petroleo", "macro",
        "precios_internos", "actividad",
    ),
)
BLOCK_BY_GROUP = {
    "oil": "petroleo",
    "macro": "macro",
    "internal_prices": "precios_internos",
    "activity": "actividad",
}


def _growth(series: pd.Series, window: int) -> pd.Series:
    # Known at origin t: value at t-1 versus value at t-1-window.
    return series.shift(1) / series.shift(1 + window) - 1.0


def build_block_features(
    price_series: Dict[str, pd.Series],
    master: pd.DataFrame,
    target: str,
    horizon: int,
) -> Dict[str, pd.DataFrame]:
    """Return one DataFrame of features per block, indexed like `master`.

    `price_series` maps each price column to its series after masking months that
    fail the coverage rule.
    """
    index = master.index
    own = price_series[target]
    other_name = next(name for name in price_series if name != target)
    other = price_series[other_name]

    blocks: Dict[str, pd.DataFrame] = {}
    own_block = pd.DataFrame(index=index)
    for window in GROWTH_WINDOWS:
        own_block[f"propio_crec_{window}m"] = _growth(own, window)
    own_block["propio_volatilidad_6m"] = own.shift(1).pct_change().rolling(6, min_periods=3).std()
    blocks["propio"] = own_block

    other_block = pd.DataFrame(index=index)
    for window in (1, 3):
        other_block[f"otro_crec_{window}m"] = _growth(other, window)
    other_block["relacion_otro_propio"] = other.shift(1) / own.shift(1)
    blocks["otro_combustible"] = other_block

    forecast_months = (index + pd.DateOffset(months=horizon)).month
    calendar = pd.DataFrame(index=index)
    calendar["mes_objetivo_sin"] = np.sin(2 * np.pi * forecast_months / 12)
    calendar["mes_objetivo_cos"] = np.cos(2 * np.pi * forecast_months / 12)
    blocks["calendario"] = calendar

    for group, block_name in BLOCK_BY_GROUP.items():
        block = pd.DataFrame(index=index)
        for column in EXOGENOUS_SERIES[group]:
            if column not in master:
                continue
            for window in (1, 3):
                block[f"{column}_crec_{window}m"] = _growth(master[column], window)
        blocks[block_name] = block

    return blocks


def columns_for_set(blocks: Dict[str, pd.DataFrame], block_names) -> List[str]:
    columns: List[str] = []
    for name in block_names:
        columns.extend(blocks[name].columns)
    return columns
