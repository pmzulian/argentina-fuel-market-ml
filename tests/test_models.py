"""Tests for temporal splitting, metrics and model selection."""

import numpy as np
import pandas as pd

from src.models.baseline import evaluate_baselines
from src.models.evaluate import compute_all_metrics
from src.models.train import DeltaRegressor, build_regressor, select_and_train, temporal_split


def _synthetic_master() -> pd.DataFrame:
    idx = pd.date_range("2000-01-01", "2026-06-01", freq="MS")
    rng = np.random.default_rng(0)
    base = 100 + 0.1 * np.arange(len(idx)) + 5 * np.sin(2 * np.pi * idx.month / 12)
    return pd.DataFrame(
        {
            "venta_gasoil": base + rng.normal(0, 1, len(idx)),
            "exog_a": rng.normal(size=len(idx)),
        },
        index=idx,
    )


def test_temporal_split_has_no_overlap_and_is_ordered():
    idx = pd.date_range("2015-01-01", "2026-06-01", freq="MS")
    X = pd.DataFrame({"a": range(len(idx))}, index=idx)
    y = pd.Series(range(len(idx)), index=idx)
    X_tr, _, X_va, _, X_te, _ = temporal_split(X, y, "2020-12-31", "2023-12-31")
    assert X_tr.index.max() < X_va.index.min()
    assert X_va.index.max() < X_te.index.min()
    assert len(X_tr) + len(X_va) + len(X_te) == len(X)


def test_temporal_split_uses_target_dates_for_long_horizons():
    idx = pd.date_range("2018-01-01", "2026-06-01", freq="MS")
    X = pd.DataFrame({"a": range(len(idx))}, index=idx)
    y = pd.Series(range(len(idx)), index=idx)
    X_tr, _, X_va, _, X_te, _ = temporal_split(
        X, y, "2020-12-31", "2023-12-31", horizon=12
    )

    assert X_tr.index.max() + pd.DateOffset(months=12) <= pd.Timestamp("2020-12-31")
    assert X_va.index.min() + pd.DateOffset(months=12) > pd.Timestamp("2020-12-31")
    assert X_va.index.max() + pd.DateOffset(months=12) <= pd.Timestamp("2023-12-31")
    assert X_te.index.min() + pd.DateOffset(months=12) > pd.Timestamp("2023-12-31")


def test_metrics_perfect_forecast_is_zero():
    y = np.array([1.0, 2.0, 3.0])
    metrics = compute_all_metrics(y, y)
    assert metrics["MAE"] == 0 and metrics["SMAPE"] == 0


def test_select_and_train_picks_best_on_validation(tmp_path, monkeypatch):
    monkeypatch.setattr("src.models.train.MODELS_DIR", tmp_path)
    comparison, result = select_and_train(
        _synthetic_master(), "venta_gasoil", horizon=1,
        model_types=["random_forest", "random_forest_delta"], save=True,
    )
    assert comparison["selected"].sum() == 1
    assert len(comparison) == 2
    assert result["train_observations"] > 0
    assert result["validation_observations"] > 0
    assert result["test_observations"] == len(result["test_predictions"])
    assert (
        result["test_predictions"].index.min() + pd.DateOffset(months=1)
        >= pd.Timestamp("2024-01-01")
    )
    assert (tmp_path / "modelo_venta_gasoil_h1.joblib").exists()


def test_delta_model_extrapolates_trend_beyond_training_range():
    idx = pd.date_range("2000-01-01", periods=120, freq="MS")
    X = pd.DataFrame({"y_lag_1": np.arange(120, dtype=float)}, index=idx)
    y = X["y_lag_1"] + 1.0
    model = DeltaRegressor(build_regressor("random_forest"), "y_lag_1").fit(X.iloc[:60], y.iloc[:60])
    pred = model.predict(X.iloc[100:])
    assert np.allclose(pred, y.iloc[100:], atol=1e-6)


def test_baselines_use_only_information_up_to_previous_period():
    idx = pd.date_range("2022-01-01", periods=40, freq="MS")
    df = pd.DataFrame({"venta_gasoil": np.arange(40, dtype=float)}, index=idx)
    res = evaluate_baselines(df, ["venta_gasoil"], horizon=3, test_start="2024-01-01")
    persistence = res[res["model"] == "Persistence"].iloc[0]
    # y_{t+3} - y_{t-1} = 4 for a unit-slope series
    assert persistence["MAE"] == 4.0


def test_baselines_exclude_low_coverage_future_targets():
    idx = pd.date_range("2022-01-01", periods=40, freq="MS")
    values = np.arange(40, dtype=float)
    values[25] = 999.0
    df = pd.DataFrame(
        {
            "precio_nafta": values,
            "precio_nafta_below_coverage_threshold": False,
        },
        index=idx,
    )
    df.loc[idx[25], "precio_nafta_below_coverage_threshold"] = True

    results = evaluate_baselines(
        df, ["precio_nafta"], horizon=1, test_start="2024-01-01", test_end="2024-12-31"
    )
    persistence = results.loc[results["model"] == "Persistence"].iloc[0]

    assert persistence["MAE"] == 2.0
