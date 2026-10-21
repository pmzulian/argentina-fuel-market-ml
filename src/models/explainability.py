"""Model interpretability and SHAP analysis module.
"""

from pathlib import Path
from typing import Dict, List, Optional
import joblib
import numpy as np
import pandas as pd

from src.config import FIGURES_DIR, METRICS_DIR, MODELS_DIR
from src.utils.helpers import setup_logger

logger = setup_logger("explainability")

try:
    import shap
    HAS_SHAP = True
except ImportError:
    HAS_SHAP = False


def compute_shap_explanations(
    model_artifact_path: Path,
    X_sample: pd.DataFrame,
    output_dir: Optional[Path] = None,
) -> pd.DataFrame:
    """Compute TreeSHAP feature attribution and global importances.

    Args:
        model_artifact_path: Path to serialized model joblib file.
        X_sample: DataFrame of features to explain.
        output_dir: Destination directory for CSV and visual reports.

    Returns:
        DataFrame ranking features by mean absolute SHAP value.
    """
    out_dir = output_dir or METRICS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    artifact = joblib.load(model_artifact_path)
    model = artifact["model"]
    # Delta wrappers expose the underlying tree model through `estimator_`.
    model = getattr(model, "estimator_", model)
    feature_names = artifact.get("feature_names", list(X_sample.columns))
    target = artifact.get("target", "unknown")

    logger.info(f"Computing feature importance for target: {target}...")

    # Keep every row: tree models handle NaN, and dropping rows could empty the sample.
    X = X_sample[feature_names].astype(float)
    X = X.fillna(X.median()).fillna(0.0)

    if HAS_SHAP:
        try:
            explainer = shap.TreeExplainer(model)
            shap_values = explainer.shap_values(X)

            # Global mean absolute SHAP
            mean_abs_shap = np.mean(np.abs(shap_values), axis=0)
            importance_df = pd.DataFrame({
                "feature": feature_names,
                "mean_abs_shap": mean_abs_shap,
            }).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)

            out_csv = out_dir / f"shap_importance_{target}.csv"
            importance_df.to_csv(out_csv, index=False)
            logger.info(f"Saved SHAP importances to {out_csv}")
            return importance_df
        except Exception as e:
            logger.warning(f"TreeSHAP calculation failed ({e}); falling back to model feature importances.")

    # Fallback to model's native feature_importances_
    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
        importance_df = pd.DataFrame({
            "feature": feature_names,
            "importance": importances,
        }).sort_values("importance", ascending=False).reset_index(drop=True)

        out_csv = out_dir / f"feature_importance_{target}.csv"
        importance_df.to_csv(out_csv, index=False)
        logger.info(f"Saved feature importances to {out_csv}")
        return importance_df

    logger.warning("Model does not provide native feature importances.")
    return pd.DataFrame()
