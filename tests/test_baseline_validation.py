import pandas as pd

from src.models.baseline_validation import build_baseline_validation


def _master() -> pd.DataFrame:
    index = pd.date_range("2013-01-01", periods=150, freq="MS")
    frame = pd.DataFrame(index=index)
    for target in ("precio_gasoil", "precio_nafta"):
        frame[target] = [float(i) for i in range(150)]
        frame[f"{target}_stations_observed"] = 1000.0
        frame[f"{target}_below_coverage_threshold"] = False
    return frame


def test_baselines_use_known_information_and_never_read_test():
    master = _master()
    per_fold, pooled = build_baseline_validation(master)
    row = per_fold[
        (per_fold.target == "precio_gasoil") & (per_fold.horizon == 3)
        & (per_fold.coverage_rule == "sin_filtro") & (per_fold.fold == "2022")
        & (per_fold.baseline == "Persistence")
    ].iloc[0]
    # Linear series: y(t+3) - y(t-1) = 4
    assert row.MAE == 4.0 and row.n_common_pairs == 12
    assert set(per_fold.fold) == {"2021", "2022", "2023"}

    changed = master.copy()
    changed.loc["2024-01-01":, ["precio_gasoil", "precio_nafta"]] = 1e9
    per_fold_changed, _ = build_baseline_validation(changed)
    pd.testing.assert_frame_equal(per_fold.drop(columns=[]), per_fold_changed)


def test_reference_requires_apto_status_and_minimizes_pooled_mae():
    _, pooled = build_baseline_validation(_master())
    chosen = pooled[pooled.reference_candidate]
    assert not chosen.empty and (chosen.status == "apto").all()
    group = chosen[(chosen.target == "precio_nafta") & (chosen.horizon == 1)
                   & (chosen.coverage_rule == "sin_filtro")]
    assert len(group) == 1 and group.iloc[0].baseline == "Persistence"
