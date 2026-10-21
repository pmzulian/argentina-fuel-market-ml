import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline

from src.features.regression_features import NESTED_SETS, build_block_features, columns_for_set
from src.models import feature_set_comparison as comparison


def _master(months: int = 150) -> pd.DataFrame:
    index = pd.date_range("2013-01-01", periods=months, freq="MS")
    rng = np.random.default_rng(1)
    frame = pd.DataFrame(index=index)
    for target in ("precio_gasoil", "precio_nafta"):
        frame[target] = 100 * np.cumprod(1 + rng.normal(0.02, 0.01, months))
        frame[f"{target}_stations_observed"] = 1000.0
        frame[f"{target}_below_coverage_threshold"] = False
    for column in (
        "petroleo_brent_internacional", "petroleo_wti_internacional", "ipc_nivel_general",
        "tipo_cambio_mayorista_promedio_ars_usd", "precio_gas_interno", "precio_crudo_interno",
        "venta_gasoil", "venta_nafta", "produccion_petroleo", "produccion_gas",
    ):
        frame[column] = 50 * np.cumprod(1 + rng.normal(0.01, 0.01, months))
    return frame


def _blocks(master):
    prices = {c: master[c] for c in ("precio_gasoil", "precio_nafta")}
    return build_block_features(prices, master, "precio_gasoil", horizon=3)


def test_features_at_origin_only_use_data_before_origin():
    master = _master()
    origin = pd.Timestamp("2020-06-01")
    base = _blocks(master)
    changed = master.copy()
    changed.loc[origin:, [c for c in changed if not c.endswith(("_observed", "_threshold"))]] *= 7.0
    altered = _blocks(changed)
    for name in base:
        pd.testing.assert_series_equal(base[name].loc[origin], altered[name].loc[origin], check_names=False)


def test_nested_sets_grow_by_one_block_and_columns_are_unique():
    blocks = _blocks(_master())
    previous: set = set()
    for block_set in NESTED_SETS:
        columns = columns_for_set(blocks, block_set)
        assert len(columns) == len(set(columns))
        assert previous < set(columns)
        previous = set(columns)


def test_comparison_never_reads_test_and_selects_simplest_within_tolerance(monkeypatch):
    monkeypatch.setattr(
        comparison, "build_candidate_models",
        lambda: {"Ridge": make_pipeline(SimpleImputer(), Ridge(alpha=1.0))},
    )
    master = _master()
    per_fold, pooled, selected = comparison.build_feature_set_comparison(master)
    assert set(per_fold.fold) <= {"2021", "2022", "2023"}

    changed = master.copy()
    changed.loc["2024-01-01":, ["precio_gasoil", "precio_nafta"]] = 1e9
    per_fold_changed, _, _ = comparison.build_feature_set_comparison(changed)
    pd.testing.assert_frame_equal(per_fold, per_fold_changed)

    key = ["target", "horizon", "coverage_rule", "model"]
    for _, row in selected.iterrows():
        group = pooled[(pooled[key] == row[key]).all(axis=1)]
        ok = group[
            group.pooled_MAE
            <= group.pooled_MAE.min() * comparison.SELECTION_TOLERANCE
        ]
        assert row.n_blocks == ok.n_blocks.min()
