"""Models and evaluation package."""

from src.models.evaluate import compute_all_metrics
from src.models.baseline import evaluate_baselines
from src.models.train import train_all_targets, train_single_target
from src.models.explainability import compute_shap_explanations

__all__ = [
    "compute_all_metrics",
    "evaluate_baselines",
    "train_all_targets",
    "train_single_target",
    "compute_shap_explanations",
]
