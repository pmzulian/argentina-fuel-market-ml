"""Visualization and reporting charts module."""

from pathlib import Path
from typing import List, Optional
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.config import FIGURES_DIR
from src.utils.helpers import setup_logger

logger = setup_logger("visualization")


def set_plotting_style():
    """Apply consistent seaborn aesthetic theme."""
    sns.set_theme(style="whitegrid", palette="deep", font="sans-serif")
    plt.rcParams["figure.autolayout"] = True
    plt.rcParams["axes.titlesize"] = 14
    plt.rcParams["axes.labelsize"] = 12


def plot_predictions_vs_actual(
    actual: pd.Series,
    predicted: pd.Series,
    target_name: str,
    save_path: Optional[Path] = None,
):
    """Plot actual observations against model forecasts."""
    set_plotting_style()
    fig, ax = plt.subplots(figsize=(12, 5))

    ax.plot(actual.index, actual.values, label="Observado (Real)", color="#1f77b4", lw=2)
    ax.plot(actual.index, predicted.values, label="Pronóstico ML", color="#d62728", lw=2, linestyle="--")

    ax.set_title(f"Pronóstico vs. Real: {target_name.replace('_', ' ').title()}")
    ax.set_xlabel("Fecha")
    ax.set_ylabel("Valor")
    ax.legend(frameon=True)

    dest = save_path or FIGURES_DIR / f"forecast_vs_actual_{target_name}.png"
    dest.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(dest, dpi=300)
    plt.close(fig)
    logger.info(f"Saved forecast plot to: {dest}")


def plot_feature_importance(
    importance_df: pd.DataFrame,
    target_name: str,
    top_n: int = 15,
    save_path: Optional[Path] = None,
):
    """Plot top N feature importances."""
    set_plotting_style()
    fig, ax = plt.subplots(figsize=(10, 6))

    top_df = importance_df.head(top_n).sort_values("mean_abs_shap" if "mean_abs_shap" in importance_df.columns else "importance")
    val_col = "mean_abs_shap" if "mean_abs_shap" in importance_df.columns else "importance"

    ax.barh(top_df["feature"], top_df[val_col], color="#2ca02c")
    ax.set_title(f"Top {top_n} Factores de Importancia: {target_name}")
    ax.set_xlabel("Impacto Promedio (|SHAP| o Importancia)")

    dest = save_path or FIGURES_DIR / f"top_features_{target_name}.png"
    dest.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(dest, dpi=300)
    plt.close(fig)
    logger.info(f"Saved feature importance plot to: {dest}")
