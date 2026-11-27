"""Crear gráficos de presentación a partir de resultados históricos guardados."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "app" / "assets"
KMEANS = ROOT / "data" / "processed"
COLORS = ["#247a70", "#b45c36", "#7458a6"]


def save_ratios() -> None:
    metrics = pd.read_csv(ASSETS / "final_test_metrics.csv")
    labels = {"precio_gasoil": "Gasoil", "precio_nafta": "Nafta"}
    fig, ax = plt.subplots(figsize=(11, 5), layout="constrained")
    for y, row in enumerate(metrics.itertuples(index=False)):
        ax.hlines(y, row.mae_ratio_ci95_low, row.mae_ratio_ci95_high, color=COLORS[0], linewidth=3)
        ax.scatter(row.mae_ratio_vs_persistence, y, color=COLORS[1], s=75, zorder=3)
        ax.text(row.mae_ratio_ci95_high + 0.04, y, f"{row.mae_ratio_vs_persistence:.2f}", va="center")
    ax.axvline(1, color="#555555", linestyle="--", label="Igualdad con Persistencia")
    ax.set_yticks(range(len(metrics)), [
        f"{labels[row.target]} · {row.horizon} mes(es)"
        for row in metrics.itertuples(index=False)
    ])
    ax.invert_yaxis()
    ax.set_xlim(right=metrics["mae_ratio_ci95_high"].max() + 0.3)
    ax.set_xlabel("MAE ElasticNet / MAE Persistencia")
    ax.set_title("Comparación en Test histórico · IC 95% de la razón", loc="left")
    ax.grid(axis="x", alpha=0.2)
    ax.legend(loc="lower right")
    fig.supxlabel("23 pares por celda · 2024-01 a 2025-11 · IC no es intervalo de precio futuro", fontsize=9)
    fig.savefig(ASSETS / "final_test_razones_ic.png", dpi=180)
    plt.close(fig)


def save_pca() -> None:
    projection = pd.read_csv(KMEANS / "kmeans_regime_train_pca.csv")
    assignments = pd.read_csv(KMEANS / "kmeans_regime_train_assignments.csv")
    selected = assignments.loc[
        (assignments["feature_set"] == "tres_variables")
        & (assignments["scaler"] == "standard") & (assignments["k"] == 3),
        ["fecha", "cluster"],
    ]
    projection = projection.merge(selected, on="fecha", how="left", validate="one_to_one")
    if projection["cluster"].isna().any():
        raise ValueError("Faltan asignaciones para la proyección PCA.")
    fig, ax = plt.subplots(figsize=(9, 6), layout="constrained")
    for cluster, color, marker in zip(range(3), COLORS, ["o", "s", "^"]):
        group = projection.loc[projection["cluster"] == cluster]
        ax.scatter(group["PC1"], group["PC2"], label=f"Grupo {cluster} · {len(group)} meses",
                   color=color, marker=marker, alpha=0.7, s=35)
    ax.set(title="K-Means en Train: proyección PCA descriptiva", xlabel="PC1", ylabel="PC2")
    ax.grid(alpha=0.2)
    ax.legend()
    fig.supxlabel("1995–2020 · tres variables, Standard, k=3 · PCA explica 83,14% de varianza; ajuste en espacio original", fontsize=9)
    fig.savefig(ASSETS / "kmeans_train_pca_grupos.png", dpi=180)
    plt.close(fig)


def save_stability() -> None:
    assignments = pd.read_csv(KMEANS / "kmeans_regime_validation_assignments.csv", parse_dates=["fecha"])
    stability = pd.read_csv(KMEANS / "kmeans_regime_train_expanding_stability.csv")
    candidates = [
        ("tres_variables_standard_k3", "Tres variables · Standard"),
        ("solo_nafta_standard_k3", "Nafta + Brent · Standard"),
        ("solo_nafta_robust_k3", "Nafta + Brent · Robust"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(14, 8), layout="constrained")
    for ax, (candidate, label) in zip(axes.flat, candidates):
        rows = assignments.loc[assignments["candidate"] == candidate]
        if rows.empty or rows["train_distance_q95"].nunique() != 1:
            raise ValueError(f"Distancias o q95 no válidos para {candidate}.")
        ax.scatter(rows["fecha"], rows["distance_to_centroid"], color=COLORS[0], s=30)
        ax.axhline(rows["train_distance_q95"].iloc[0], color=COLORS[1], linestyle="--", label="q95 Train")
        ax.set(title=label, xlabel="Mes de Validación", ylabel="Distancia al centroide")
        ax.xaxis.set_major_locator(mdates.YearLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        ax.set_xlim(pd.Timestamp("2020-12-01"), pd.Timestamp("2023-12-31"))
        ax.grid(axis="y", alpha=0.2)
        ax.legend()
    ax = axes.flat[3]
    rows = stability.loc[stability["candidate"] == "tres_variables_standard_k3"]
    if rows.empty:
        raise ValueError("Falta la estabilidad por ventanas del candidato conjunto.")
    labels = rows["train_end_a"].str[:4] + " / " + rows["train_end_b"].str[:4]
    ax.barh(labels, rows["ari"], color=COLORS[0])
    ax.set(xlim=(0, 1), xlabel="ARI · acuerdo de asignaciones",
           title="Candidato conjunto: ventanas de Train")
    ax.invert_yaxis()
    fig.suptitle("K-Means: distancia y estabilidad temporal")
    fig.supxlabel("Distancias: Validación 2021–2023 · ARI: 264 meses comunes de 1995–2016 · etiquetas arbitrarias", fontsize=9)
    fig.savefig(ASSETS / "kmeans_validacion_estabilidad.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    save_ratios()
    save_pca()
    save_stability()
