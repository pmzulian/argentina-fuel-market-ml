import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer

from src.models import candidate_validation as cv


def _master() -> pd.DataFrame:
    index = pd.date_range("2013-01-01", periods=150, freq="MS")
    rng = np.random.default_rng(0)
    frame = pd.DataFrame(index=index)
    for target in ("precio_gasoil", "precio_nafta"):
        frame[target] = 100 + np.arange(150) * 2.0 + rng.normal(0, 1, 150)
        frame[f"{target}_stations_observed"] = 1000.0
        frame[f"{target}_below_coverage_threshold"] = False
    return frame


def _fast_models(monkeypatch):
    monkeypatch.setattr(
        cv, "build_candidate_models",
        lambda: {"Ridge": make_pipeline(SimpleImputer(), Ridge(alpha=1.0))},
    )


def test_candidates_share_persistence_sample_and_never_read_test(monkeypatch):
    _fast_models(monkeypatch)
    master = _master()
    per_fold, pooled = cv.build_candidate_validation(master)
    assert set(per_fold.formulation) == {"nivel", "delta"}
    assert set(per_fold.fold) <= {"2021", "2022", "2023"}
    assert (pooled.n_eval_pairs > 0).all()

    changed = master.copy()
    changed.loc["2024-01-01":, ["precio_gasoil", "precio_nafta"]] = 1e9
    per_fold_changed, _ = cv.build_candidate_validation(changed)
    pd.testing.assert_frame_equal(per_fold, per_fold_changed)


def test_delta_formulation_beats_level_on_trending_series(monkeypatch):
    _fast_models(monkeypatch)
    _, pooled = cv.build_candidate_validation(_master())
    row = pooled[(pooled.target == "precio_gasoil") & (pooled.horizon == 1)
                 & (pooled.coverage_rule == "sin_filtro")].set_index("formulation")
    assert row.loc["delta", "pooled_MAE"] <= row.loc["nivel", "pooled_MAE"] + 1.0
    assert row.loc["delta", "mae_vs_persistence"] < 1.0
