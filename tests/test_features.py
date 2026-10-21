from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from src.features.calendar import add_calendar_features
from src.features.lags import add_growth_rates, add_lag_features, add_rolling_features
from src.features.selection import evaluate_lagged_correlations, rank_macroeconomic_features
from src.features.forecasting import prepare_features_and_targets


def test_calendar_features():
    dates = pd.date_range("2020-01-01", periods=12, freq="MS")
    df = pd.DataFrame({"dummy": range(12)}, index=dates)
    df_cal = add_calendar_features(df)

    assert "mes" in df_cal.columns
    assert "trimestre" in df_cal.columns
    assert "anio" in df_cal.columns
    assert "mes_sin" in df_cal.columns
    assert "mes_cos" in df_cal.columns
    assert "trimestre_sin" in df_cal.columns
    assert "trimestre_cos" in df_cal.columns

    assert df_cal["mes"].iloc[0] == 1
    assert df_cal["trimestre"].iloc[0] == 1
    assert df_cal["anio"].iloc[0] == 2020
    assert np.isclose(df_cal["mes_sin"].iloc[0], np.sin(2 * np.pi * 1 / 12))


def test_lag_features():
    dates = pd.date_range("2020-01-01", periods=24, freq="MS")
    df = pd.DataFrame({"series_a": range(24)}, index=dates)
    df_lags = add_lag_features(df, columns=["series_a"], lags=[1, 3, 6, 12])

    assert "series_a_lag_1" in df_lags.columns
    assert "series_a_lag_3" in df_lags.columns
    assert "series_a_lag_6" in df_lags.columns
    assert "series_a_lag_12" in df_lags.columns

    assert pd.isna(df_lags["series_a_lag_1"].iloc[0])
    assert df_lags["series_a_lag_1"].iloc[1] == 0
    assert df_lags["series_a_lag_3"].iloc[3] == 0


def test_rolling_features_shift_prevents_leakage():
    dates = pd.date_range("2020-01-01", periods=10, freq="MS")
    df = pd.DataFrame({"target": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0, 100.0]}, index=dates)
    df_roll = add_rolling_features(df, columns=["target"], windows=[3])

    assert "target_ma_3" in df_roll.columns
    assert "target_std_3" in df_roll.columns

    # Period 0 (shifted) -> NaN
    assert pd.isna(df_roll["target_ma_3"].iloc[0])
    # Period 1: shifted value is 10.0
    assert df_roll["target_ma_3"].iloc[1] == pytest.approx(10.0)
    # Period 3: shifted values are 10, 20, 30 -> mean 20.0 (does not include period 3's 40.0)
    assert df_roll["target_ma_3"].iloc[3] == pytest.approx(20.0)


def test_growth_rates():
    dates = pd.date_range("2020-01-01", periods=24, freq="MS")
    df = pd.DataFrame({"val": [100.0 * (1.1 ** i) for i in range(24)]}, index=dates)
    df_growth = add_growth_rates(df, columns=["val"])

    assert "val_var_mom" in df_growth.columns
    assert "val_var_yoy" in df_growth.columns
    assert df_growth["val_var_mom"].iloc[1] == pytest.approx(0.1, rel=1e-3)


def test_evaluate_lagged_correlations_and_ranking(tmp_path):
    dates = pd.date_range("2010-01-01", periods=100, freq="MS")
    x = np.linspace(1, 100, 100)
    df = pd.DataFrame({
        "target_1": x,
        "target_2": x * 2,
        "feat_cov": x + np.random.normal(0, 0.1, 100),
        "feat_short": [1.0] * 20 + [np.nan] * 80,
    }, index=dates)

    corrs = evaluate_lagged_correlations(df, "feat_cov", "target_1", lags=[0, 1], min_obs=50)
    assert corrs[0] > 0.95

    # Short feature has only 20 observations, min_obs=50 should set correlation to 0.0
    corrs_short = evaluate_lagged_correlations(df, "feat_short", "target_1", lags=[0], min_obs=50)
    assert corrs_short[0] == 0.0

    out_file = tmp_path / "ranking.csv"
    ranking = rank_macroeconomic_features(
        df,
        feature_cols=["feat_cov"],
        targets=["target_1", "target_2"],
        lags=[0, 1],
        min_obs=50,
        output_path=out_file,
    )
    assert len(ranking) == 1
    assert ranking["composite_score"].iloc[0] > 0.9
    assert out_file.exists()


def test_price_forecasting_excludes_low_coverage_target_and_features():
    dates = pd.date_range("2020-01-01", periods=36, freq="MS")
    df = pd.DataFrame(
        {
            "precio_gasoil": np.arange(100.0, 136.0),
            "precio_gasoil_stations_observed": 10,
            "precio_gasoil_below_coverage_threshold": False,
        },
        index=dates,
    )
    df.loc[dates[24], "precio_gasoil_below_coverage_threshold"] = True

    features, target = prepare_features_and_targets(df, "precio_gasoil", horizon=1)

    assert dates[23] not in features.index
    assert "precio_gasoil_stations_observed" not in features.columns
    assert "precio_gasoil_below_coverage_threshold" not in features.columns
    assert "precio_gasoil_stations_observed_lag_1" not in features.columns
    assert "precio_gasoil_below_coverage_threshold_lag_1" not in features.columns


def test_forecast_calendar_features_refer_to_target_month():
    dates = pd.date_range("2020-01-01", periods=36, freq="MS")
    df = pd.DataFrame(
        {"venta_gasoil": np.arange(100.0, 136.0)},
        index=dates,
    )

    features, _ = prepare_features_and_targets(df, "venta_gasoil", horizon=1)

    assert features.loc[dates[1], "mes"] == 3
    assert features.loc[dates[1], "trimestre"] == 1
