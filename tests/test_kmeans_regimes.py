import numpy as np
import pandas as pd
import pytest

from src.features.kmeans_regimes import (
    FEATURE_COLUMNS,
    build_regime_feature_matrix,
    prepare_regime_matrices,
)
from src.models.kmeans_regime_analysis import fit_kmeans_candidates
from src.models.kmeans_regime_validation import _frozen_candidate_validation


def _master(start="1993-01-01", end="2023-12-01"):
    index = pd.date_range(start, end, freq="MS")
    step = np.arange(len(index), dtype=float)
    master = pd.DataFrame(
        {
            "venta_gasoil": 1000 + step * 3,
            "venta_nafta": 500 + step * 2,
            "petroleo_brent_internacional": 40 + step * 0.1,
        },
        index=index,
    )
    master.loc[master.index < "1994-01-01", ["venta_gasoil", "venta_nafta"]] = np.nan
    return master


def test_matrix_uses_calendar_lags_and_excludes_post_validation_data():
    master = _master(end="2024-03-01")
    master = master.drop(pd.Timestamp("1993-03-01"))
    matrix = build_regime_feature_matrix(master)

    assert matrix.index.max() == pd.Timestamp("2023-12-01")
    assert pd.isna(matrix.loc["1993-04-01", "petroleo_brent_internacional_mom"])
    assert pd.isna(matrix.loc["1994-03-01", "venta_gasoil_yoy"])
    assert pd.isna(matrix.loc["1994-03-01", "venta_nafta_yoy"])
    assert matrix.loc["1995-01-01", "venta_gasoil_yoy"] == pytest.approx(36 / 1036)


def test_scalers_are_fitted_on_train_and_validation_is_preserved():
    master = _master()
    outputs = prepare_regime_matrices(master)
    raw = outputs["raw_complete"]
    train = raw.loc[raw.index <= "2020-12-01", list(FEATURE_COLUMNS)]
    validation_scaled = outputs["standard_scaled"].loc["2021-01-01":]
    parameters = outputs["scaling_parameters"]
    standard = parameters[parameters["scaler"] == "standard"].set_index("feature")

    assert len(train) == 312
    assert len(validation_scaled) == 36
    assert np.allclose(standard.loc[list(FEATURE_COLUMNS), "center_train"], train.mean())
    assert outputs["standard_scaled"].index.equals(raw.index)
    assert outputs["robust_scaled"].index.equals(raw.index)
    assert outputs["solo_gasoil_standard_scaled"].shape == (348, 2)
    assert outputs["solo_nafta_robust_scaled"].shape == (348, 2)


def test_matrix_rejects_duplicate_dates_and_missing_columns():
    master = _master()
    duplicated = pd.concat([master, master.iloc[[0]]]).sort_index()
    with pytest.raises(ValueError, match="duplicate"):
        build_regime_feature_matrix(duplicated)

    with pytest.raises(ValueError, match="missing required columns"):
        build_regime_feature_matrix(master.drop(columns=["venta_nafta"]))


def test_kmeans_candidates_fit_train_only_and_return_original_scale_profiles():
    matrices = prepare_regime_matrices(_master())
    results = fit_kmeans_candidates(matrices)

    assert len(results["metrics"]) == 3 * 2 * 5
    assert results["metrics"].query("k_requested == 1")["silhouette"].isna().all()
    assert results["assignments"]["fecha"].max() == pd.Timestamp("2020-12-01")
    assert set(results["cluster_profiles"]["k"]) == {2, 3, 4, 5}
    assert len(results["scaler_stability"]) == 3 * 4
    assert len(results["year_distribution"]["year"].unique()) == 26
    centers = results["centroids_original_scale"]
    for feature_set, features in (
        ("tres_variables", FEATURE_COLUMNS),
        ("solo_gasoil", ("venta_gasoil_yoy", "petroleo_brent_internacional_mom")),
        ("solo_nafta", ("venta_nafta_yoy", "petroleo_brent_internacional_mom")),
    ):
        subset = centers.loc[centers["feature_set"] == feature_set, list(features)]
        assert subset.notna().all().all()


def test_frozen_candidate_validation_reports_only_2021_to_2023():
    matrices = prepare_regime_matrices(_master())
    results = _frozen_candidate_validation(matrices)

    assignments = results["validation_assignments"]
    annual = results["validation_annual"]
    assert assignments["fecha"].min() == pd.Timestamp("2021-01-01")
    assert assignments["fecha"].max() == pd.Timestamp("2023-12-01")
    assert len(annual) == 3 * 3
    assert (annual["n_eligible"] == 12).all()
    assert (annual["n_calendar_months"] == 12).all()
