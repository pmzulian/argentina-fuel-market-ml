"""Temporal validation and stability checks for frozen K-Means candidates."""

from itertools import combinations
from pathlib import Path
from typing import Dict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

from src.config import MASTER_DATASET_PATH, PROCESSED_DATA_DIR
from src.features.kmeans_regimes import (
    TRAIN_END,
    VALIDATION_END,
    VALIDATION_START,
    prepare_regime_matrices,
)
from src.models.kmeans_regime_analysis import (
    FEATURE_SETS,
    N_INIT,
    RANDOM_STATE,
)

CANDIDATES = (
    ("tres_variables_standard_k3", "tres_variables", "standard", 3),
    ("solo_nafta_standard_k3", "solo_nafta", "standard", 3),
    ("solo_nafta_robust_k3", "solo_nafta", "robust", 3),
)
SEEDS = (0, 1, 7, 21, 42, 99, 2026)
EXPANDING_ENDS = (
    pd.Timestamp("2016-12-01"),
    pd.Timestamp("2018-12-01"),
    TRAIN_END,
)


def _read_master_through_validation() -> pd.DataFrame:
    first_row = pd.read_csv(
        MASTER_DATASET_PATH,
        index_col=0,
        parse_dates=True,
        nrows=1,
    )
    if first_row.empty:
        raise ValueError(f"master dataset is empty: {MASTER_DATASET_PATH}")
    start = first_row.index[0]
    nrows = (
        (VALIDATION_END.year - start.year) * 12
        + VALIDATION_END.month
        - start.month
        + 1
    )
    if nrows <= 0:
        raise ValueError("master dataset starts after the validation period.")
    master = pd.read_csv(
        MASTER_DATASET_PATH,
        index_col=0,
        parse_dates=True,
        nrows=nrows,
    )
    if master.index.max() > VALIDATION_END:
        raise ValueError(
            "master must be in chronological monthly order through validation end."
        )
    return master


def _profile_rows(
    raw: pd.DataFrame,
    labels: np.ndarray,
    candidate: str,
    feature_set: str,
    scaler: str,
) -> pd.DataFrame:
    data = raw.copy()
    data["cluster"] = labels
    rows = []
    for cluster in range(data["cluster"].nunique()):
        group = data.loc[data["cluster"] == cluster]
        row = {
            "candidate": candidate,
            "feature_set": feature_set,
            "scaler": scaler,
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
        rows.append(row)
    return pd.DataFrame(rows)


def _frozen_candidate_validation(
    matrices: Dict[str, pd.DataFrame],
) -> Dict[str, pd.DataFrame]:
    raw = matrices["raw_complete"]
    train_dates = raw.index[raw.index <= TRAIN_END]
    validation_dates = pd.DatetimeIndex(raw.index[
        (raw.index >= VALIDATION_START) & (raw.index <= VALIDATION_END)
    ])
    validation_raw = raw.loc[validation_dates]
    assignment_rows = []
    annual_rows = []
    profile_frames = []

    for candidate, feature_set, scaler, k in CANDIDATES:
        features = FEATURE_SETS[feature_set]
        scaled_name = f"{scaler}_scaled"
        train_x = matrices[scaled_name].loc[train_dates, features].to_numpy()
        validation_x = matrices[scaled_name].loc[validation_dates, features].to_numpy()
        model = KMeans(
            n_clusters=k,
            n_init=N_INIT,
            random_state=RANDOM_STATE,
        )
        train_labels = model.fit_predict(train_x)
        validation_labels = model.predict(validation_x)
        train_distances = model.transform(train_x)[
            np.arange(len(train_labels)), train_labels
        ]
        validation_distances = model.transform(validation_x)[
            np.arange(len(validation_labels)), validation_labels
        ]
        train_distance_q95 = float(np.quantile(train_distances, 0.95))
        exceeds_train_q95 = validation_distances > train_distance_q95
        assignment_rows.append(
            pd.DataFrame(
                {
                    "candidate": candidate,
                    "feature_set": feature_set,
                    "scaler": scaler,
                    "k": k,
                    "fecha": validation_dates,
                    "year": validation_dates.year,
                    "cluster": validation_labels,
                    "distance_to_centroid": validation_distances,
                    "train_distance_q95": train_distance_q95,
                    "distance_exceeds_train_q95": exceeds_train_q95,
                }
            )
        )


        annual = pd.DataFrame(
            {
                "year": validation_dates.year,
                "cluster": validation_labels,
                "distance_to_centroid": validation_distances,
                "distance_exceeds_train_q95": exceeds_train_q95,
            }
        )
        for year in range(VALIDATION_START.year, VALIDATION_END.year + 1):
            group = annual.loc[annual["year"] == year]
            n_eligible = len(group)
            cluster_counts = group["cluster"].value_counts()
            year_x = validation_x[group.index.to_numpy()]
            year_labels = group["cluster"].to_numpy()
            year_clusters = np.unique(year_labels)
            year_silhouette = (
                float(silhouette_score(year_x, year_labels))
                if 2 <= len(year_clusters) < len(year_labels)
                else np.nan
            )
            annual_rows.append(
                {
                    "candidate": candidate,
                    "feature_set": feature_set,
                    "scaler": scaler,
                    "k": k,
                    "year": int(year),
                    "n_calendar_months": 12,
                    "n_eligible": n_eligible,
                    "eligible_share": n_eligible / 12,
                    "n_clusters_observed": group["cluster"].nunique(),
                    "silhouette": year_silhouette,
                    "distance_median": float(group["distance_to_centroid"].median()),
                    "distance_q95": float(group["distance_to_centroid"].quantile(0.95)),
                    "distance_max": float(group["distance_to_centroid"].max()),
                    "n_distance_exceeds_train_q95": int(
                        group["distance_exceeds_train_q95"].sum()
                    ),
                    "distance_exceeds_train_q95_share": float(
                        group["distance_exceeds_train_q95"].mean()
                    ),
                    **{
                        f"n_cluster_{cluster}": int(cluster_counts.get(cluster, 0))
                        for cluster in range(k)
                    },
                }
            )
        profile_frames.append(
            _profile_rows(
                validation_raw,
                validation_labels,
                candidate,
                feature_set,
                scaler,
            )
        )

    return {
        "validation_assignments": pd.concat(assignment_rows, ignore_index=True),
        "validation_annual": pd.DataFrame(annual_rows),
        "validation_profiles": pd.concat(profile_frames, ignore_index=True),
    }


def _seed_stability(
    matrices: Dict[str, pd.DataFrame],
) -> Dict[str, pd.DataFrame]:
    raw = matrices["raw_complete"]
    train_dates = raw.index[raw.index <= TRAIN_END]
    rows = []
    pair_rows = []
    train_labels_by_candidate = {}
    for candidate, feature_set, scaler, k in CANDIDATES:
        features = FEATURE_SETS[feature_set]
        train_x = matrices[f"{scaler}_scaled"].loc[train_dates, features].to_numpy()
        seed_labels = {}
        for seed in SEEDS:
            model = KMeans(n_clusters=k, n_init=N_INIT, random_state=seed)
            labels = model.fit_predict(train_x)
            seed_labels[seed] = labels
            sizes = np.bincount(labels, minlength=k)
            rows.append(
                {
                    "candidate": candidate,
                    "seed": seed,
                    "n_train": len(labels),
                    "smallest_cluster_n": int(sizes.min()),
                }
            )
        train_labels_by_candidate[candidate] = seed_labels[RANDOM_STATE]
        for seed_a, seed_b in combinations(SEEDS, 2):
            pair_rows.append(
                {
                    "candidate": candidate,
                    "seed_a": seed_a,
                    "seed_b": seed_b,
                    "n_train": len(train_dates),
                    "ari": float(
                        adjusted_rand_score(seed_labels[seed_a], seed_labels[seed_b])
                    ),
                }
            )

    seed_pairs = pd.DataFrame(pair_rows)
    seed_summary = (
        seed_pairs.groupby("candidate")["ari"]
        .agg(ari_min="min", ari_median="median", ari_max="max")
        .reset_index()
    )
    seed_summary = seed_summary.merge(
        pd.DataFrame(rows)
        .groupby("candidate")["smallest_cluster_n"]
        .agg(minimum_cluster_n="min", median_minimum_cluster_n="median")
        .reset_index(),
        on="candidate",
    )

    comparison_rows = []
    for candidate_a, candidate_b in combinations(train_labels_by_candidate, 2):
        comparison_rows.append(
            {
                "candidate_a": candidate_a,
                "candidate_b": candidate_b,
                "n_common_train_months": len(train_dates),
                "ari": float(
                    adjusted_rand_score(
                        train_labels_by_candidate[candidate_a],
                        train_labels_by_candidate[candidate_b],
                    )
                ),
            }
        )
    return {
        "seed_runs": pd.DataFrame(rows),
        "seed_pairwise_ari": seed_pairs,
        "seed_stability_summary": seed_summary,
        "candidate_assignment_ari": pd.DataFrame(comparison_rows),
    }


def _expanding_window_stability(
    matrices: Dict[str, pd.DataFrame],
) -> pd.DataFrame:
    raw = matrices["raw_complete"]
    features = FEATURE_SETS["tres_variables"]
    fits = {}
    common_end = EXPANDING_ENDS[0]
    common_dates = raw.index[
        (raw.index <= common_end) & (raw.index <= TRAIN_END)
    ]
    for end_date in EXPANDING_ENDS:
        fit_dates = raw.index[(raw.index <= end_date) & (raw.index <= TRAIN_END)]
        fit_data = raw.loc[fit_dates, features]
        scaler = StandardScaler().fit(fit_data)
        model = KMeans(n_clusters=3, n_init=N_INIT, random_state=RANDOM_STATE)
        model.fit(scaler.transform(fit_data))
        shared_x = scaler.transform(raw.loc[common_dates, features])
        fits[end_date] = model.predict(shared_x)

    rows = []
    for end_a, end_b in combinations(EXPANDING_ENDS, 2):
        rows.append(
            {
                "candidate": "tres_variables_standard_k3",
                "train_end_a": end_a,
                "train_end_b": end_b,
                "n_common_historical_months": len(common_dates),
                "common_first_date": common_dates.min(),
                "common_last_date": common_dates.max(),
                "ari": float(adjusted_rand_score(fits[end_a], fits[end_b])),
            }
        )
    return pd.DataFrame(rows)


def _save_validation_plot(annual: pd.DataFrame, output_dir: Path) -> None:
    candidates = [candidate[0] for candidate in CANDIDATES]
    fig, axes = plt.subplots(1, len(candidates), figsize=(15, 4), sharey=True)
    for axis, candidate in zip(axes, candidates):
        rows = annual.loc[annual["candidate"] == candidate]
        for cluster in range(3):
            axis.plot(
                rows["year"],
                rows[f"n_cluster_{cluster}"],
                marker="o",
                label=f"Cluster {cluster}",
            )
        axis.set_title(candidate.replace("_", " "))
        axis.set_xticks([2021, 2022, 2023])
        axis.set_xlabel("Año")
        axis.grid(True, alpha=0.3)
    axes[0].set_ylabel("Meses asignados (de 12 elegibles)")
    axes[-1].legend()
    fig.tight_layout()
    fig.savefig(output_dir / "kmeans_regime_validation_assignments.png", dpi=150)
    plt.close(fig)


def run_kmeans_regime_validation(
    output_dir: Path = PROCESSED_DATA_DIR,
) -> Dict[str, pd.DataFrame]:
    """Validate frozen candidates and measure Train-only clustering stability."""
    master = _read_master_through_validation()
    matrices = prepare_regime_matrices(master)
    outputs = {}
    outputs.update(_frozen_candidate_validation(matrices))
    outputs.update(_seed_stability(matrices))
    outputs["expanding_window_stability"] = _expanding_window_stability(matrices)
    output_dir.mkdir(parents=True, exist_ok=True)
    filenames = {
        "validation_assignments": "kmeans_regime_validation_assignments.csv",
        "validation_annual": "kmeans_regime_validation_annual.csv",
        "validation_profiles": "kmeans_regime_validation_profiles.csv",
        "seed_runs": "kmeans_regime_train_seed_runs.csv",
        "seed_pairwise_ari": "kmeans_regime_train_seed_pairwise_ari.csv",
        "seed_stability_summary": "kmeans_regime_train_seed_stability.csv",
        "candidate_assignment_ari": "kmeans_regime_train_candidate_ari.csv",
        "expanding_window_stability": "kmeans_regime_train_expanding_stability.csv",
    }
    for key, filename in filenames.items():
        outputs[key].to_csv(output_dir / filename, index=False)
    _save_validation_plot(outputs["validation_annual"], output_dir)
    return outputs


if __name__ == "__main__":
    result = run_kmeans_regime_validation()
    print(
        f"Validated {len(CANDIDATES)} frozen candidates over "
        f"{len(result['validation_assignments'])} observations; "
        f"Train seed/expanding stability reports generated."
    )
