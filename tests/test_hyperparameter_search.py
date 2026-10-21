import numpy as np
import pandas as pd

from src.models import hyperparameter_search as hs


def _master(months: int = 150) -> pd.DataFrame:
    index = pd.date_range("2013-01-01", periods=months, freq="MS")
    rng = np.random.default_rng(2)
    frame = pd.DataFrame(index=index)
    for target in ("precio_gasoil", "precio_nafta"):
        frame[target] = 100 * np.cumprod(1 + rng.normal(0.02, 0.01, months))
        frame[f"{target}_stations_observed"] = 1000.0
        frame[f"{target}_below_coverage_threshold"] = False
    return frame


def _small_grids(monkeypatch):
    monkeypatch.setattr(
        hs, "_grids",
        lambda: {
            "Ridge": [{"alpha": 1.0}, {"alpha": 100.0}],
            "ElasticNet": [{"alpha": 0.2, "l1_ratio": 0.5}],
            "RandomForest": [{"max_depth": 2, "min_samples_leaf": 5}],
            "XGBoost": [{"max_depth": 1, "learning_rate": 0.08, "n_estimators": 50}],
        },
    )


def test_search_never_reads_test_and_counts_configs(monkeypatch):
    _small_grids(monkeypatch)
    master = _master()
    per_fold, pooled, walk, selection = hs.build_hyperparameter_search(master)
    assert set(per_fold.fold) <= {"2021", "2022", "2023"}
    assert pooled.groupby("model").n_configs_tried.first().to_dict() == {
        "ElasticNet": 1, "RandomForest": 1, "Ridge": 2, "XGBoost": 1,
    }
    assert len(selection) == 4 and not walk.empty

    changed = master.copy()
    changed.loc["2024-01-01":, ["precio_gasoil", "precio_nafta"]] = 1e9
    per_fold_changed, *_ = hs.build_hyperparameter_search(changed)
    pd.testing.assert_frame_equal(per_fold, per_fold_changed)


def test_walk_forward_selects_on_first_fold_and_scores_later_ones(monkeypatch):
    _small_grids(monkeypatch)
    per_fold, _, walk, _ = hs.build_hyperparameter_search(_master())
    assert (walk.selection_fold < walk.score_folds).all()
    row = walk.iloc[0]
    sub = per_fold[
        (per_fold.target == row.target) & (per_fold.horizon == row.horizon)
        & (per_fold.formulation == row.formulation) & (per_fold.feature_set == row.feature_set)
        & (per_fold.model == row.model) & (per_fold.params == row.selected_config)
        & (per_fold.fold.isin(row.score_folds.split(",")))
    ]
    assert np.isclose(sub.MAE.mean(), row.walk_forward_MAE)


def test_tree_replaces_linear_only_under_complexity_rule():
    base = {"target": "t", "horizon": 1, "formulation": "f", "feature_set": "s", "config_id": 0}
    best = pd.DataFrame([
        {**base, "model": "Ridge", "pooled_MAE": 100.0},
        {**base, "model": "XGBoost", "pooled_MAE": 85.0},
    ])
    folds = lambda tree: pd.DataFrame([
        {**base, "model": "Ridge", "fold": "2022", "MAE": 100.0},
        {**base, "model": "Ridge", "fold": "2023", "MAE": 100.0},
        {**base, "model": "XGBoost", "fold": "2022", "MAE": tree[0]},
        {**base, "model": "XGBoost", "fold": "2023", "MAE": tree[1]},
    ])
    assert hs._select_per_cell(best, folds((80.0, 90.0))).iloc[0].model == "XGBoost"
    assert hs._select_per_cell(best, folds((60.0, 110.0))).iloc[0].model == "Ridge"
