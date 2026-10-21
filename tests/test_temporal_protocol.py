import pandas as pd

from src.models.temporal_protocol import build_protocol_tables, run_temporal_protocol


def _master(months: int = 150) -> pd.DataFrame:
    index = pd.date_range("2013-01-01", periods=months, freq="MS")
    frame = pd.DataFrame(index=index)
    for target in ("precio_gasoil", "precio_nafta"):
        frame[target] = 100.0
        frame[f"{target}_stations_observed"] = 1000.0
        frame[f"{target}_below_coverage_threshold"] = False
    return frame


def test_pairs_are_assigned_by_target_date_and_test_is_count_only():
    folds, summary = build_protocol_tables(_master())
    row = folds[
        (folds.target == "precio_gasoil") & (folds.horizon == 3)
        & (folds.coverage_rule == "sin_filtro") & (folds.fold == "2022")
    ].iloc[0]
    assert row.eval_first_target_date == pd.Timestamp("2022-01-01")
    assert row.eval_last_target_date == pd.Timestamp("2022-12-01")
    assert row.train_last_target_date < pd.Timestamp("2022-01-01")
    test = folds[folds.fold == "test"]
    assert set(test.eval_role) == {"test_solo_conteo"}
    assert not test.fold_ok.any()
    assert (summary.status == "apto").all()


def test_low_coverage_months_reduce_pairs_and_gaps_block_lag_and_target():
    master = _master()
    master.loc["2022-06-01", "precio_gasoil_below_coverage_threshold"] = True
    master.loc["2022-07-01", "precio_nafta"] = None
    folds, _ = build_protocol_tables(master)

    def validation_pairs(target, rule):
        return folds[
            (folds.target == target) & (folds.horizon == 1)
            & (folds.coverage_rule == rule) & (folds.fold == "2022")
        ].n_eval_pairs.iloc[0]

    assert validation_pairs("precio_gasoil", "sin_filtro") == 12
    assert validation_pairs("precio_gasoil", "flag_legacy") == 10
    assert validation_pairs("precio_nafta", "sin_filtro") == 10


def test_coverage_threshold_ignores_test_period_and_short_history_is_insufficient(tmp_path):
    master = _master()
    master.loc["2024-01-01":, "precio_nafta_stations_observed"] = 10.0
    folds, _ = build_protocol_tables(master)
    rule = folds[(folds.target == "precio_nafta") & (folds.coverage_rule == "mediana_80pct")]
    assert rule[rule.fold == "2023"].n_eval_pairs.min() == 12
    assert rule[rule.fold == "test"].n_eval_pairs.max() == 0

    short = _master(60)
    path = tmp_path / "master.csv"
    short.to_csv(path)
    _, summary = run_temporal_protocol(path, tmp_path)
    assert (summary.status == "insuficiente").all()
    assert (tmp_path / "temporal_protocol_folds.csv").exists()
