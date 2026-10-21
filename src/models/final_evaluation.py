"""Final selection freeze and single evaluation on the untouched Test period.

Step 1 (`freeze_spec`) writes the selected configuration per target/horizon from the
Validation search into a JSON file, before any Test data is scored.
Step 2 (`evaluate_test`) refits each frozen configuration on every pair whose target
date is <= 2023-12 and scores pairs with target date >= 2024-01 once, next to the
pre-selected Persistence baseline. Results are written with a lock file; a second run
is refused unless explicitly reopened, because repeated looks would turn Test into a
tuning set.
"""

import argparse
import ast
import json
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.preprocessing import StandardScaler

from src.config import MASTER_DATASET_PATH, METRICS_DIR
from src.models.evaluate import compute_all_metrics
from src.models.hyperparameter_search import (
    FEATURE_SETS,
    RULE,
    _make_model,
    _prepare,
)
from src.utils.helpers import setup_logger

logger = setup_logger("final_evaluation")

DEVELOPMENT_END = pd.Timestamp("2023-12-01")
BOOTSTRAP_BLOCK = 3
BOOTSTRAP_DRAWS = 2000
BOOTSTRAP_SEED = 42
SPEC_NAME = "final_model_spec.json"
RESULT_NAMES = ("final_test_metrics.csv", "final_test_predictions.csv")
LOCK_NAME = "final_test.lock"


def freeze_spec(selected_path: Path, spec_path: Path) -> list:
    selected = pd.read_csv(selected_path)
    spec = [
        {
            "target": row.target,
            "horizon": int(row.horizon),
            "model": row.model,
            "formulation": row.formulation,
            "feature_set": row.feature_set,
            "params": ast.literal_eval(row.params),
            "selection_reason": row.selection_reason,
            "validation_pooled_MAE": float(row.pooled_MAE),
            "validation_persistence_MAE": float(row.persistence_MAE),
        }
        for row in selected.itertuples()
    ]
    spec_path.write_text(json.dumps(spec, indent=2, ensure_ascii=False), encoding="utf-8")
    return spec


def _block_bootstrap_ratio(model_err, base_err, rng) -> tuple[float, float]:
    """95% interval of mean|model error| / mean|baseline error| with moving blocks."""
    n = len(model_err)
    block = min(BOOTSTRAP_BLOCK, n)
    starts = np.arange(n - block + 1)
    ratios = []
    for _ in range(BOOTSTRAP_DRAWS):
        picks = rng.choice(starts, size=int(np.ceil(n / block)))
        idx = np.concatenate([np.arange(s, s + block) for s in picks])[:n]
        ratios.append(model_err[idx].mean() / base_err[idx].mean())
    return float(np.percentile(ratios, 2.5)), float(np.percentile(ratios, 97.5))


def evaluate_spec(master: pd.DataFrame, spec: list) -> tuple[pd.DataFrame, pd.DataFrame]:
    master = master.sort_index()
    metric_rows, prediction_frames = [], []
    for item in spec:
        target, horizon = item["target"], item["horizon"]
        blocks, y, last_price, target_dates = _prepare(master, target, horizon)
        features = pd.concat([blocks[name] for name in FEATURE_SETS[item["feature_set"]]], axis=1)
        relative = item["formulation"] == "cambio_relativo"
        y_fit = (y / last_price - 1.0) if relative else (y - last_price)

        train = target_dates <= DEVELOPMENT_END
        test = target_dates > DEVELOPMENT_END
        model = TransformedTargetRegressor(
            regressor=_make_model(item["model"], item["params"]), transformer=StandardScaler()
        )
        model.fit(features[train], y_fit[train])
        raw = model.predict(features[test])
        pred = last_price[test] * (1.0 + raw) if relative else last_price[test] + raw
        fit_raw = model.predict(features[train])
        fit_pred = last_price[train] * (1.0 + fit_raw) if relative else last_price[train] + fit_raw

        actual = y[test].to_numpy()
        model_metrics = compute_all_metrics(actual, pred.to_numpy())
        base_metrics = compute_all_metrics(actual, last_price[test].to_numpy())
        train_metrics = compute_all_metrics(y[train].to_numpy(), fit_pred.to_numpy())
        model_err = np.abs(actual - pred.to_numpy())
        base_err = np.abs(actual - last_price[test].to_numpy())
        low, high = _block_bootstrap_ratio(
            model_err, base_err, np.random.default_rng(BOOTSTRAP_SEED)
        )
        dates = target_dates[test]
        metric_rows.append(
            {
                "target": target,
                "horizon": horizon,
                "model": item["model"],
                "formulation": item["formulation"],
                "feature_set": item["feature_set"],
                "params": str(item["params"]),
                "coverage_rule": RULE,
                "n_train_pairs": int(train.sum()),
                "n_test_pairs": int(test.sum()),
                "test_first_target_date": dates.min().date(),
                "test_last_target_date": dates.max().date(),
                "model_MAE": model_metrics["MAE"],
                "model_RMSE": model_metrics["RMSE"],
                "model_SMAPE": model_metrics["SMAPE"],
                "persistence_MAE": base_metrics["MAE"],
                "persistence_RMSE": base_metrics["RMSE"],
                "persistence_SMAPE": base_metrics["SMAPE"],
                "mae_ratio_vs_persistence": model_metrics["MAE"] / base_metrics["MAE"],
                "mae_ratio_ci95_low": low,
                "mae_ratio_ci95_high": high,
                "share_dates_model_better": float((model_err < base_err).mean()),
                "train_MAE": train_metrics["MAE"],
                "validation_pooled_MAE": item["validation_pooled_MAE"],
                "validation_persistence_MAE": item["validation_persistence_MAE"],
            }
        )
        prediction_frames.append(
            pd.DataFrame(
                {
                    "target": target,
                    "horizon": horizon,
                    "target_date": dates,
                    "origin_date": last_price[test].index,
                    "actual": actual,
                    "predicted": pred.to_numpy(),
                    "persistence": last_price[test].to_numpy(),
                }
            )
        )
    return pd.DataFrame(metric_rows), pd.concat(prediction_frames, ignore_index=True)


def evaluate_test(
    master_path: Optional[Path] = None,
    output_dir: Optional[Path] = None,
    reopen: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    out = output_dir or METRICS_DIR
    out.mkdir(parents=True, exist_ok=True)
    lock = out / LOCK_NAME
    if lock.exists() and not reopen:
        raise RuntimeError(
            f"Test was already evaluated ({lock.read_text(encoding='utf-8').strip()}). "
            "Repeated evaluation would turn Test into a tuning set; pass --reopen only "
            "to reproduce the same frozen result."
        )
    spec_path = out / SPEC_NAME
    if not spec_path.exists():
        freeze_spec(out / "hyperparameter_search_selected.csv", spec_path)
        logger.info(f"Frozen specification written to {spec_path}.")
    spec = json.loads(spec_path.read_text(encoding="utf-8"))

    master = pd.read_csv(master_path or MASTER_DATASET_PATH, index_col=0, parse_dates=True)
    metrics, predictions = evaluate_spec(master, spec)
    metrics.to_csv(out / RESULT_NAMES[0], index=False)
    predictions.to_csv(out / RESULT_NAMES[1], index=False)
    if not lock.exists():
        lock.write_text(
            f"evaluated through master {master.index.max():%Y-%m} using {SPEC_NAME}", encoding="utf-8"
        )
    return metrics, predictions


def plot_test_predictions(output_dir: Optional[Path] = None, figures_dir: Optional[Path] = None) -> Path:
    """Actual vs predicted and residuals from the saved predictions (no refit)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from src.config import FIGURES_DIR

    predictions = pd.read_csv(
        (output_dir or METRICS_DIR) / RESULT_NAMES[1], parse_dates=["target_date"]
    )
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), sharex=True)
    for ax, ((target, horizon), frame) in zip(axes.ravel(), predictions.groupby(["target", "horizon"])):
        ax.plot(frame.target_date, frame.actual, "k-o", ms=3, label="Real")
        ax.plot(frame.target_date, frame.predicted, "-s", ms=3, label="Modelo")
        ax.plot(frame.target_date, frame.persistence, "--", label="Persistence")
        ax.set_title(f"{target} h={horizon}")
        ax.set_ylabel("ARS/litro")
        ax.grid(alpha=0.3)
    axes[0, 0].legend()
    fig.suptitle("Test final: fechas objetivo 2024-01 en adelante (cobertura flag_legacy)")
    fig.autofmt_xdate()
    destination = (figures_dir or FIGURES_DIR) / "final_test_actual_vs_predicted.png"
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return destination


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--reopen", action="store_true", help="Reproduce the frozen evaluation.")
    evaluate_test(reopen=parser.parse_args().reopen)
    plot_test_predictions()
