"""Exploratory diagnostics for monthly retail-fuel regression targets."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from src.config import (
    FIGURES_DIR,
    PROCESSED_RETAIL_GRADE_AUDIT_PATH,
    REPORTS_DIR,
)
from src.utils.helpers import setup_logger

logger = setup_logger("regression_eda")
DEVELOPMENT_TRAIN_END = pd.Timestamp("2020-12-01")
DEVELOPMENT_VALIDATION_END = pd.Timestamp("2023-12-01")
PROVISIONAL_COVERAGE_FRACTION = 0.8

TARGETS = {
    "precio_gasoil": {
        "column": "precio_gasoil_pooled_product_median",
        "coverage_column": "precio_gasoil_stations_observed",
        "label": "Gasoil",
    },
    "precio_nafta": {
        "column": "precio_nafta_pooled_product_median",
        "coverage_column": "precio_nafta_stations_observed",
        "label": "Nafta",
    },
}
GRADES = {
    "precio_gasoil_grado2": "Gasoil grado 2",
    "precio_gasoil_grado3": "Gasoil grado 3",
    "precio_nafta_super": "Nafta súper",
    "precio_nafta_premium": "Nafta premium",
}


def _target_period(date: pd.Timestamp) -> str:
    if date <= DEVELOPMENT_TRAIN_END:
        return "Train candidato"
    if date <= DEVELOPMENT_VALIDATION_END:
        return "Validación candidata"
    return "Test candidato"


def _last_complete_calendar_month(today: pd.Timestamp | None = None) -> pd.Timestamp:
    reference_date = pd.Timestamp(today) if today is not None else pd.Timestamp.today()
    return (reference_date.to_period("M") - 1).to_timestamp()


def _provisional_coverage_threshold(
    monthly: pd.DataFrame,
    target_column: str,
    coverage_column: str,
) -> float:
    development = monthly.loc[
        monthly["fecha"].le(DEVELOPMENT_VALIDATION_END)
        & monthly[target_column].notna(),
        coverage_column,
    ].dropna()
    if development.empty:
        raise ValueError(
            f"No development-period coverage values for {target_column}."
        )
    return float(
        development.median() * PROVISIONAL_COVERAGE_FRACTION
    )


def _monthly_changes(series: pd.Series) -> pd.DataFrame:
    """Calculate percentage changes only between adjacent observed months."""
    ordered = series.dropna().sort_index()
    changes = ordered.pct_change(fill_method=None)
    month_ordinals = ordered.index.year * 12 + ordered.index.month
    adjacent = np.r_[False, np.diff(month_ordinals) == 1]
    changes = changes.where(adjacent)
    return pd.DataFrame(
        {
            "fecha": ordered.index,
            "precio": ordered.to_numpy(),
            "precio_mes_anterior": ordered.shift(1).to_numpy(),
            "variacion_pct": changes.to_numpy() * 100,
        }
    )


def _target_summary(
    monthly: pd.DataFrame,
    target_name: str,
    target_column: str,
    coverage_column: str,
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
]:
    series = monthly.set_index("fecha")[target_column].sort_index()
    coverage = monthly.set_index("fecha")[coverage_column].sort_index()
    observed = series.dropna()
    active_coverage = coverage.loc[observed.index]
    if observed.empty:
        raise ValueError(f"No observed values for {target_name} in the audit data.")

    threshold_stations = _provisional_coverage_threshold(
        monthly,
        target_column,
        coverage_column,
    )
    rows = []
    for period_name, period_start, period_end in (
        ("Train candidato", None, DEVELOPMENT_TRAIN_END),
        (
            "Validación candidata",
            DEVELOPMENT_TRAIN_END + pd.offsets.MonthBegin(1),
            DEVELOPMENT_VALIDATION_END,
        ),
        (
            "Test candidato",
            DEVELOPMENT_VALIDATION_END + pd.offsets.MonthBegin(1),
            observed.index.max(),
        ),
    ):
        period_values = observed
        period_coverage = active_coverage
        if period_start is not None:
            period_values = period_values.loc[period_values.index >= period_start]
            period_coverage = period_coverage.loc[period_coverage.index >= period_start]
        if period_end is not None:
            period_values = period_values.loc[period_values.index <= period_end]
            period_coverage = period_coverage.loc[period_coverage.index <= period_end]
        eligible = period_coverage.ge(threshold_stations)
        covered_values = period_values.loc[eligible]
        rows.append(
            {
                "target": target_name,
                "period": period_name,
                "target_months_observed": len(period_values),
                "target_months_at_provisional_coverage": int(eligible.sum()),
                "first_observed_month": (
                    period_values.index.min() if not period_values.empty else pd.NaT
                ),
                "last_observed_month": (
                    period_values.index.max() if not period_values.empty else pd.NaT
                ),
                "median_ars_per_liter": period_values.median(),
                "mean_ars_per_liter": period_values.mean(),
                "std_ars_per_liter": period_values.std(),
                "p10_ars_per_liter": period_values.quantile(0.1),
                "p90_ars_per_liter": period_values.quantile(0.9),
                "median_stations": period_coverage.median(),
                "provisional_minimum_stations": threshold_stations,
                "covered_median_ars_per_liter": covered_values.median(),
                "covered_p10_ars_per_liter": covered_values.quantile(0.1),
                "covered_p90_ars_per_liter": covered_values.quantile(0.9),
            }
        )

    period_summary = pd.DataFrame(rows)
    monthly_changes = _monthly_changes(series)
    current_coverage = coverage.reindex(pd.DatetimeIndex(monthly_changes["fecha"]))
    previous_dates = pd.DatetimeIndex(monthly_changes["fecha"]) - pd.offsets.MonthBegin(1)
    previous_coverage = coverage.reindex(previous_dates)
    monthly_changes["stations_observed"] = current_coverage.to_numpy()
    monthly_changes["previous_month_stations_observed"] = previous_coverage.to_numpy()
    monthly_changes["passes_provisional_coverage"] = (
        current_coverage.ge(threshold_stations).to_numpy()
        & previous_coverage.ge(threshold_stations).to_numpy()
    )
    monthly_changes["variacion_pct_provisional_coverage"] = monthly_changes[
        "variacion_pct"
    ].where(monthly_changes["passes_provisional_coverage"])
    monthly_changes["target"] = target_name

    change_summaries = []
    seasonality_tables = []
    for sample_name, column in (
        ("todos_los_meses_consecutivos", "variacion_pct"),
        ("umbral_provisional_80pct", "variacion_pct_provisional_coverage"),
    ):
        changes_observed = monthly_changes.dropna(subset=[column]).copy()
        change_summaries.append(
            {
                "target": target_name,
                "sample": sample_name,
                "adjacent_month_changes": len(changes_observed),
                "median_monthly_change_pct": changes_observed[column].median(),
                "mean_monthly_change_pct": changes_observed[column].mean(),
                "p10_monthly_change_pct": changes_observed[column].quantile(0.1),
                "p90_monthly_change_pct": changes_observed[column].quantile(0.9),
                "largest_increase_pct": changes_observed[column].max(),
                "largest_decrease_pct": changes_observed[column].min(),
            }
        )
        changes_observed["month_of_year"] = changes_observed["fecha"].dt.month
        seasonality = (
            changes_observed.groupby("month_of_year")[column]
            .agg(
                observations="count",
                median_change_pct="median",
                mean_change_pct="mean",
                p10_change_pct=lambda values: values.quantile(0.1),
                p90_change_pct=lambda values: values.quantile(0.9),
            )
            .reset_index()
        )
        seasonality.insert(0, "sample", sample_name)
        seasonality.insert(0, "target", target_name)
        seasonality_tables.append(seasonality)

    changes_for_extremes = monthly_changes.dropna(subset=["variacion_pct"]).copy()
    changes_for_extremes = changes_for_extremes.sort_values(
        "variacion_pct",
        key=lambda values: values.abs(),
        ascending=False,
    ).head(10)
    extreme_changes = changes_for_extremes[
        [
            "target",
            "fecha",
            "precio_mes_anterior",
            "precio",
            "variacion_pct",
            "previous_month_stations_observed",
            "stations_observed",
            "passes_provisional_coverage",
        ]
    ].reset_index(drop=True)
    return (
        period_summary,
        pd.DataFrame(change_summaries),
        pd.concat(seasonality_tables, ignore_index=True),
        extreme_changes,
        monthly_changes,
    )


def _plot_levels(monthly: pd.DataFrame, output_dir: Path) -> None:
    figure, axes = plt.subplots(2, 1, figsize=(13, 9), sharex=True)
    for ax, (target, specification) in zip(axes, TARGETS.items()):
        ax.plot(
            monthly["fecha"],
            monthly[specification["column"]],
            marker=".",
            markersize=3,
            linewidth=1,
            color="#1f77b4",
        )
        ax.axvline(DEVELOPMENT_TRAIN_END, color="#4c72b0", linestyle="--")
        ax.axvline(DEVELOPMENT_VALIDATION_END, color="#dd8452", linestyle="--")
        ax.set_title(f"{specification['label']}: precio nominal mensual")
        ax.set_ylabel("ARS/litro")
        ax.grid(alpha=0.25)
    axes[-1].set_xlabel("Mes objetivo")
    figure.suptitle(
        "Targets minoristas: observaciones disponibles y cortes candidatos",
        fontsize=15,
    )
    figure.tight_layout()
    figure.savefig(output_dir / "regression_eda_price_levels.png", dpi=180)
    plt.close(figure)


def _plot_coverage(monthly: pd.DataFrame, output_dir: Path) -> None:
    figure, axes = plt.subplots(2, 1, figsize=(13, 8), sharex=True)
    for ax, (target, specification) in zip(axes, TARGETS.items()):
        observed = monthly[specification["column"]].notna()
        threshold = _provisional_coverage_threshold(
            monthly,
            specification["column"],
            specification["coverage_column"],
        )
        ax.plot(
            monthly["fecha"],
            monthly[specification["coverage_column"]].where(observed),
            color="#55a868",
            linewidth=1,
        )
        ax.axhline(
            threshold,
            color="#c44e52",
            linestyle="--",
            label=f"80% de la mediana Train+Validación ({threshold:.0f})",
        )
        ax.set_title(f"Cobertura mensual: {specification['label']}")
        ax.set_ylabel("Estaciones")
        ax.legend(loc="upper left")
        ax.grid(alpha=0.25)
    axes[-1].set_xlabel("Mes objetivo")
    figure.tight_layout()
    figure.savefig(output_dir / "regression_eda_station_coverage.png", dpi=180)
    plt.close(figure)


def _monthly_changes_figure(monthly_changes: pd.DataFrame) -> Figure:
    figure, axes = plt.subplots(2, 2, figsize=(16, 9), constrained_layout=True)
    colors = {True: "#247a70", False: "#b45c36"}
    labels = {
        True: "Ambos meses alcanzan la referencia",
        False: "Al menos un mes no alcanza la referencia",
    }
    for row, (target, specification) in enumerate(TARGETS.items()):
        changes = monthly_changes.loc[
            monthly_changes["target"].eq(target)
            & monthly_changes["variacion_pct"].notna()
        ].copy()
        changes["fecha"] = pd.to_datetime(changes["fecha"])
        recent = changes.loc[changes["fecha"].ge(pd.Timestamp("2017-01-01"))]
        for column, sample in enumerate((changes, recent)):
            ax = axes[row, column]
            ax.axhline(0, color="#5e6966", linewidth=0.9, zorder=0)
            for covered in (True, False):
                group = sample.loc[sample["passes_provisional_coverage"].eq(covered)]
                ax.scatter(
                    group["fecha"],
                    group["variacion_pct"],
                    s=32,
                    alpha=0.8,
                    color=colors[covered],
                    marker="o" if covered else "D",
                    label=labels[covered],
                )
            if column == 0:
                ax.set_yscale("symlog", linthresh=10)
                if not sample.empty:
                    extreme = sample.iloc[sample["variacion_pct"].abs().to_numpy().argmax()]
                    ax.annotate(
                        f"{extreme['fecha']:%Y-%m}: {extreme['variacion_pct']:+.1f}%",
                        (extreme["fecha"], extreme["variacion_pct"]),
                        xytext=(8, -15),
                        textcoords="offset points",
                        fontsize=9,
                    )
            view = (
                "Histórico completo · escala simétrica logarítmica"
                if column == 0 else "Desde 2017 · escala lineal"
            )
            ax.set_title(f"{specification['label']} — {view} (n={len(sample)})", loc="left")
            ax.set_ylabel("Variación mensual (%)")
            ax.set_xlabel("Mes del cambio")
            ax.grid(axis="y", alpha=0.2)
            ax.spines[["top", "right"]].set_visible(False)
    handles, legend_labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(
        handles,
        legend_labels,
        loc="outside lower center",
        ncol=2,
        title=(
            "Referencia provisional: 80% de la mediana de estaciones reportantes "
            "en desarrollo hasta 2023; no garantiza representatividad.\n"
            "Escala histórica: lineal entre -10% y +10%, logarítmica fuera de ese tramo."
        ),
    )
    figure.suptitle("Cambios entre meses consecutivos con precio observado", fontsize=17)
    return figure


def _plot_changes(
    monthly_changes: pd.DataFrame,
    seasonality: pd.DataFrame,
    output_dir: Path,
) -> None:
    figure = _monthly_changes_figure(monthly_changes)
    figure.savefig(output_dir / "regression_eda_monthly_changes.png", dpi=180)
    plt.close(figure)

    figure, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    for ax, target in zip(axes, TARGETS):
        data = seasonality.loc[
            seasonality["target"].eq(target)
            & seasonality["sample"].eq("umbral_provisional_80pct")
        ]
        ax.bar(data["month_of_year"], data["median_change_pct"], color="#8172b2")
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_title(f"{target}: cambio mediano por mes (cobertura provisional)")
        ax.set_xlabel("Mes")
        ax.set_xticks(range(1, 13))
        ax.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("Variación mensual mediana (%)")
    figure.tight_layout()
    figure.savefig(output_dir / "regression_eda_month_of_year_changes.png", dpi=180)
    plt.close(figure)


def _plot_split_distributions(
    monthly: pd.DataFrame,
    output_dir: Path,
) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(13, 5))
    period_order = [
        "Train candidato",
        "Validación candidata",
        "Test candidato",
    ]
    for ax, (target, specification) in zip(axes, TARGETS.items()):
        frame = monthly[["fecha", specification["column"]]].dropna().copy()
        frame["period"] = frame["fecha"].map(_target_period)
        data = [
            frame.loc[frame["period"].eq(period), specification["column"]].to_numpy()
            for period in period_order
        ]
        ax.boxplot(data, tick_labels=period_order, showfliers=True)
        ax.set_title(f"{specification['label']}: distribución por período candidato")
        ax.set_ylabel("ARS/litro nominal")
        ax.tick_params(axis="x", rotation=20)
        ax.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    figure.savefig(output_dir / "regression_eda_split_distributions.png", dpi=180)
    plt.close(figure)


def _plot_grade_levels(monthly: pd.DataFrame, output_dir: Path) -> None:
    figure, axes = plt.subplots(2, 1, figsize=(13, 9), sharex=True)
    for ax, family, grades in (
        (
            axes[0],
            "Gasoil",
            ["precio_gasoil_grado2", "precio_gasoil_grado3"],
        ),
        (
            axes[1],
            "Nafta",
            ["precio_nafta_super", "precio_nafta_premium"],
        ),
    ):
        for column in grades:
            ax.plot(
                monthly["fecha"],
                monthly[column],
                linewidth=1,
                label=GRADES[column],
            )
        ax.set_title(f"{family}: mediana mensual por grado")
        ax.set_ylabel("ARS/litro")
        ax.legend()
        ax.grid(alpha=0.25)
    axes[-1].set_xlabel("Mes objetivo")
    figure.tight_layout()
    figure.savefig(output_dir / "regression_eda_grade_levels.png", dpi=180)
    plt.close(figure)


def build_regression_eda(
    input_path: Path = PROCESSED_RETAIL_GRADE_AUDIT_PATH,
    metrics_dir: Path | None = None,
    figures_dir: Path | None = None,
) -> dict[str, pd.DataFrame]:
    """Create split, change, seasonality, and quality diagnostics from monthly targets."""
    if not input_path.exists():
        raise FileNotFoundError(
            f"Retail audit data not found at {input_path}. "
            "Run `python -m src.data.audit_retail_fuel_prices` first."
        )
    monthly = pd.read_csv(input_path, parse_dates=["fecha"]).sort_values("fecha")
    required = {
        "fecha",
        *GRADES,
        *(specification["column"] for specification in TARGETS.values()),
        *(specification["coverage_column"] for specification in TARGETS.values()),
    }
    missing = required.difference(monthly.columns)
    if missing:
        raise ValueError(f"Retail audit data is missing columns: {sorted(missing)}")
    if monthly["fecha"].duplicated().any():
        raise ValueError("Retail audit data contains duplicate monthly dates.")
    last_complete_month = _last_complete_calendar_month()
    incomplete_month_rows = monthly["fecha"].gt(last_complete_month)
    if incomplete_month_rows.any():
        logger.info(
            "Excluding %s incomplete/future monthly rows after %s from EDA",
            int(incomplete_month_rows.sum()),
            last_complete_month.strftime("%Y-%m"),
        )
        monthly = monthly.loc[~incomplete_month_rows].copy()
    if monthly.empty:
        raise ValueError(
            "No completed monthly observations are available for regression EDA."
        )

    metrics_output = metrics_dir or (REPORTS_DIR / "metrics")
    figures_output = figures_dir or FIGURES_DIR
    metrics_output.mkdir(parents=True, exist_ok=True)
    figures_output.mkdir(parents=True, exist_ok=True)

    period_summaries = []
    change_summaries = []
    seasonality_tables = []
    extreme_changes = []
    monthly_change_tables = []
    for target, specification in TARGETS.items():
        (
            period_summary,
            change_summary,
            seasonality,
            extremes,
            monthly_changes,
        ) = _target_summary(
            monthly,
            target,
            specification["column"],
            specification["coverage_column"],
        )
        period_summaries.append(period_summary)
        change_summaries.append(change_summary)
        seasonality_tables.append(seasonality)
        extreme_changes.append(extremes)
        monthly_change_tables.append(monthly_changes)

    outputs = {
        "period_summary": pd.concat(period_summaries, ignore_index=True),
        "change_summary": pd.concat(change_summaries, ignore_index=True),
        "seasonality": pd.concat(seasonality_tables, ignore_index=True),
        "extreme_changes": pd.concat(extreme_changes, ignore_index=True),
        "monthly_changes": pd.concat(monthly_change_tables, ignore_index=True),
    }
    for name, frame in outputs.items():
        frame.to_csv(metrics_output / f"regression_eda_{name}.csv", index=False)

    _plot_levels(monthly, figures_output)
    _plot_coverage(monthly, figures_output)
    _plot_changes(outputs["monthly_changes"], outputs["seasonality"], figures_output)
    _plot_split_distributions(monthly, figures_output)
    _plot_grade_levels(monthly, figures_output)
    logger.info(
        "Generated regression EDA tables in %s and figures in %s",
        metrics_output,
        figures_output,
    )
    return outputs


if __name__ == "__main__":
    build_regression_eda()
