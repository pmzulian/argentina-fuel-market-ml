"""Fit exploratory K-Means candidates on the development training period."""

from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score

from src.config import MASTER_DATASET_PATH, PROCESSED_DATA_DIR
from src.features.kmeans_regimes import (
    FEATURE_COLUMNS,
    TRAIN_END,
    prepare_regime_matrices,
)

RANDOM_STATE = 42
N_INIT = 10
K_VALUES = (1, 2, 3, 4, 5)
FEATURE_SETS = {
    "tres_variables": list(FEATURE_COLUMNS),
    "solo_gasoil": [
        "venta_gasoil_yoy",
        "petroleo_brent_internacional_mom",
    ],
    "solo_nafta": [
        "venta_nafta_yoy",
        "petroleo_brent_internacional_mom",
    ],
}
SCALERS = ("standard", "robust")


def _cluster_profile(
    raw: pd.DataFrame,
    labels: np.ndarray,
    feature_set: str,
    scaler: str,
    k: int,
) -> pd.DataFrame:
    data = raw.copy()
    data["cluster"] = labels
    summaries = []
    for cluster in range(data["cluster"].nunique()):
        group = data.loc[data["cluster"] == cluster]
        row = {
            "feature_set": feature_set,
            "scaler": scaler,
            "k": k,
            "cluster": cluster,
            "n_months": len(group),
            "share": len(group) / len(data),
        }
        for feature in FEATURE_SETS[feature_set]:
            values = group[feature]
            row.update(
                {
                    f"{feature}_mean": float(values.mean()),
                    f"{feature}_median": float(values.median()),
                    f"{feature}_q25": float(values.quantile(0.25)),
                    f"{feature}_q75": float(values.quantile(0.75)),
                    f"{feature}_min": float(values.min()),
                    f"{feature}_max": float(values.max()),
                }
            )
        summaries.append(row)
    return pd.DataFrame(summaries)


def fit_kmeans_candidates(matrices: Dict[str, pd.DataFrame]) -> Dict[str, pd.DataFrame]:
    """Fit k=1..5 on Train for each predeclared feature/scaler combination."""
    raw = matrices["raw_complete"]
    train_dates = raw.index[raw.index <= TRAIN_END]
    raw_train = raw.loc[train_dates]
    metrics: List[dict] = []
    assignment_frames: List[pd.DataFrame] = []
    centroid_frames: List[pd.DataFrame] = []
    profile_frames: List[pd.DataFrame] = []
    for feature_set, features in FEATURE_SETS.items():
        for scaler in SCALERS:
            scaled = matrices[
                "standard_scaled" if scaler == "standard" else "robust_scaled"
            ].loc[train_dates, features]
            scaled_values = scaled.to_numpy()
            original = raw_train[features]
            for k in K_VALUES:
                model = KMeans(
                    n_clusters=k,
                    n_init=N_INIT,
                    random_state=RANDOM_STATE,
                )
                labels = model.fit_predict(scaled_values)
                unique_labels = np.unique(labels)
                silhouette = (
                    float(silhouette_score(scaled_values, labels))
                    if 2 <= len(unique_labels) < len(labels)
                    else np.nan
                )
                counts = pd.Series(labels).value_counts()
                metrics.append(
                    {
                        "feature_set": feature_set,
                        "scaler": scaler,
                        "k_requested": k,
                        "n_clusters_observed": len(unique_labels),
                        "inertia": float(model.inertia_),
                        "silhouette": silhouette,
                        "smallest_cluster_n": int(counts.min()),
                        "smallest_cluster_share": float(counts.min() / len(labels)),
                        "random_state": RANDOM_STATE,
                        "n_init": N_INIT,
                        "n_train": len(labels),
                    }
                )

                if k == 1:
                    continue
                distances = model.transform(scaled_values)
                assignment_frames.append(
                    pd.DataFrame(
                        {
                            "feature_set": feature_set,
                            "scaler": scaler,
                            "k": k,
                            "cluster": labels,
                            "distance_to_centroid": distances[
                                np.arange(len(labels)), labels
                            ],
                            "fecha": train_dates,
                        }
                    )
                )
                scaler_parameters = (
                    matrices["scaling_parameters"]
                    .query("scaler == @scaler")
                    .set_index("feature")
                    .loc[features, ["center_train", "scale_train"]]
                )
                centers = pd.DataFrame(
                    model.cluster_centers_
                    * scaler_parameters["scale_train"].to_numpy()
                    + scaler_parameters["center_train"].to_numpy(),
                    columns=features,
                )
                centers.insert(0, "cluster", np.arange(k))
                centers.insert(0, "k", k)
                centers.insert(0, "scaler", scaler)
                centers.insert(0, "feature_set", feature_set)
                centroid_frames.append(centers)
                profile_frames.append(
                    _cluster_profile(original, labels, feature_set, scaler, k)
                )

    assignments = pd.concat(assignment_frames, ignore_index=True)
    year_distribution = (
        assignments.assign(year=lambda frame: frame["fecha"].dt.year)
        .groupby(["feature_set", "scaler", "k", "year", "cluster"])
        .size()
        .rename("n_months")
        .reset_index()
    )
    stability_rows = []
    for feature_set in FEATURE_SETS:
        for k in K_VALUES[1:]:
            labels_by_scaler = {}
            for scaler in SCALERS:
                labels_by_scaler[scaler] = (
                    assignments.loc[
                        (assignments["feature_set"] == feature_set)
                        & (assignments["scaler"] == scaler)
                        & (assignments["k"] == k)
                    ]
                    .sort_values("fecha")["cluster"]
                    .to_numpy()
                )
            stability_rows.append(
                {
                    "feature_set": feature_set,
                    "k": k,
                    "n_train": len(labels_by_scaler["standard"]),
                    "ari_standard_vs_robust": float(
                        adjusted_rand_score(
                            labels_by_scaler["standard"],
                            labels_by_scaler["robust"],
                        )
                    ),
                }
            )

    return {
        "metrics": pd.DataFrame(metrics),
        "assignments": assignments,
        "centroids_original_scale": pd.concat(centroid_frames, ignore_index=True),
        "cluster_profiles": pd.concat(profile_frames, ignore_index=True),
        "year_distribution": year_distribution,
        "scaler_stability": pd.DataFrame(stability_rows),
    }


def _pca_projection(
    matrices: Dict[str, pd.DataFrame],
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    dates = matrices["raw_complete"].index
    train_dates = dates[dates <= TRAIN_END]
    train_scaled = matrices["standard_scaled"].loc[
        train_dates, list(FEATURE_COLUMNS)
    ]
    pca = PCA(n_components=2)
    scores = pca.fit_transform(train_scaled)
    projection = pd.DataFrame(
        {
            "fecha": train_dates,
            "PC1": scores[:, 0],
            "PC2": scores[:, 1],
        }
    )
    variance = pd.DataFrame(
        {
            "component": ["PC1", "PC2"],
            "explained_variance_ratio": pca.explained_variance_ratio_,
            "cumulative_explained_variance": np.cumsum(
                pca.explained_variance_ratio_
            ),
        }
    )
    return projection, variance


def _save_diagnostics(metrics: pd.DataFrame, pca: pd.DataFrame, out: Path) -> None:
    feature_sets = list(FEATURE_SETS)
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    for feature_set in feature_sets:
        for scaler in SCALERS:
            rows = metrics[
                (metrics["feature_set"] == feature_set)
                & (metrics["scaler"] == scaler)
            ]
            label = f"{feature_set} / {scaler}"
            axes[0].plot(
                rows["k_requested"],
                rows["inertia"],
                marker="o",
                label=label,
            )
            silhouette = rows.dropna(subset=["silhouette"])
            axes[1].plot(
                silhouette["k_requested"],
                silhouette["silhouette"],
                marker="o",
                label=label,
            )
    axes[0].set(title="Inercia en Train", xlabel="k", ylabel="Inercia")
    axes[1].set(title="Silhouette en Train", xlabel="k", ylabel="Silhouette")
    for axis in axes:
        axis.set_xticks(K_VALUES)
        axis.grid(True, alpha=0.3)
        axis.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "kmeans_regime_train_metrics.png", dpi=150)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(7, 6))
    axis.scatter(pca["PC1"], pca["PC2"], s=20, alpha=0.7)
    axis.set(
        title="PCA descriptivo de Train (tres variables, StandardScaler)",
        xlabel="PC1",
        ylabel="PC2",
    )
    axis.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "kmeans_regime_train_pca.png", dpi=150)
    plt.close(fig)


def run_kmeans_regime_analysis(
    output_dir: Path = PROCESSED_DATA_DIR,
) -> Dict[str, pd.DataFrame]:
    """Run the predeclared Train-only K-Means comparison and save artifacts."""
    master = pd.read_csv(MASTER_DATASET_PATH, index_col=0, parse_dates=True)
    matrices = prepare_regime_matrices(master)
    results = fit_kmeans_candidates(matrices)
    projection, variance = _pca_projection(matrices)
    results["pca_train_projection"] = projection
    results["pca_train_variance"] = variance
    output_dir.mkdir(parents=True, exist_ok=True)
    filenames = {
        "metrics": "kmeans_regime_train_metrics.csv",
        "assignments": "kmeans_regime_train_assignments.csv",
        "centroids_original_scale": "kmeans_regime_train_centroids.csv",
        "cluster_profiles": "kmeans_regime_train_profiles.csv",
        "year_distribution": "kmeans_regime_train_year_distribution.csv",
        "scaler_stability": "kmeans_regime_train_scaler_stability.csv",
        "pca_train_projection": "kmeans_regime_train_pca.csv",
        "pca_train_variance": "kmeans_regime_train_pca_variance.csv",
    }
    for key, filename in filenames.items():
        results[key].to_csv(output_dir / filename, index=False)
    _save_diagnostics(results["metrics"], projection, output_dir)
    return results


if __name__ == "__main__":
    outputs = run_kmeans_regime_analysis()
    print(
        f"Fitted {len(outputs['metrics'])} Train-only K-Means configurations; "
        f"{len(outputs['assignments'])} monthly assignments saved."
    )
