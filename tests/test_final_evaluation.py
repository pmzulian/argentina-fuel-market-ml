import json

import numpy as np
import pandas as pd
import pytest

from src.models import final_evaluation as fe


def _master(months: int = 150) -> pd.DataFrame:
    index = pd.date_range("2013-01-01", periods=months, freq="MS")
    rng = np.random.default_rng(3)
    frame = pd.DataFrame(index=index)
    for target in ("precio_gasoil", "precio_nafta"):
        frame[target] = 100 * np.cumprod(1 + rng.normal(0.02, 0.01, months))
        frame[f"{target}_stations_observed"] = 1000.0
        frame[f"{target}_below_coverage_threshold"] = False
    return frame


def _selected(path):
    rows = [
        {
            "target": target, "horizon": horizon, "model": "Ridge",
            "formulation": "cambio_relativo", "feature_set": "propio",
            "params": "{'alpha': 10.0}", "selection_reason": "mejor lineal",
            "pooled_MAE": 30.0, "persistence_MAE": 48.0,
        }
        for target in ("precio_gasoil", "precio_nafta") for horizon in (1, 3)
    ]
    pd.DataFrame(rows).to_csv(path / "hyperparameter_search_selected.csv", index=False)


def test_freeze_writes_spec_and_test_scores_only_post_2023_targets(tmp_path):
    _selected(tmp_path)
    master = _master()
    master.to_csv(tmp_path / "master.csv")
    metrics, predictions = fe.evaluate_test(tmp_path / "master.csv", tmp_path)
    spec = json.loads((tmp_path / fe.SPEC_NAME).read_text(encoding="utf-8"))
    assert len(spec) == 4 and spec[0]["params"] == {"alpha": 10.0}
    assert (predictions.target_date >= "2024-01-01").all()
    assert (predictions.origin_date < predictions.target_date).all()
    assert (metrics.test_first_target_date.astype(str) >= "2024-01-01").all()
    assert (metrics.mae_ratio_ci95_low <= metrics.mae_ratio_ci95_high).all()


def test_training_never_uses_test_targets(tmp_path):
    _selected(tmp_path)
    master = _master()
    master.to_csv(tmp_path / "master.csv")
    first, _ = fe.evaluate_test(tmp_path / "master.csv", tmp_path)
    changed = master.copy()
    changed.loc["2024-02-01":, ["precio_gasoil", "precio_nafta"]] *= 3.0
    _, predictions = fe.evaluate_spec(changed, json.loads((tmp_path / fe.SPEC_NAME).read_text()))
    # Same training window: predictions for the first test origin only depend on data before it.
    original = pd.read_csv(tmp_path / fe.RESULT_NAMES[1], parse_dates=["target_date"])
    key = (original.target == "precio_gasoil") & (original.horizon == 1)
    first_date = original[key].target_date.min()
    old = original[key & (original.target_date == first_date)].predicted.iloc[0]
    new = predictions[
        (predictions.target == "precio_gasoil") & (predictions.horizon == 1)
        & (predictions.target_date == first_date)
    ].predicted.iloc[0]
    assert np.isclose(old, new)


def test_second_evaluation_is_refused_unless_reopened(tmp_path):
    _selected(tmp_path)
    _master().to_csv(tmp_path / "master.csv")
    fe.evaluate_test(tmp_path / "master.csv", tmp_path)
    with pytest.raises(RuntimeError):
        fe.evaluate_test(tmp_path / "master.csv", tmp_path)
    fe.evaluate_test(tmp_path / "master.csv", tmp_path, reopen=True)
