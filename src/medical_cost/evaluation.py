"""Model evaluation: regression metrics on the held-out test set."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from .config import PATHS
from .io import load_joblib, save_json
from .logger import get_logger
from .training import SplitData

logger = get_logger(__name__)


def compute_metrics(model, x_test: pd.DataFrame, y_test: pd.Series) -> dict:
    """Return regression metrics (MAE, MSE, RMSE, R2) for a fitted model."""
    y_pred = model.predict(x_test)
    mse = mean_squared_error(y_test, y_pred)
    return {
        "mae": round(mean_absolute_error(y_test, y_pred), 2),
        "mse": round(mse, 2),
        "rmse": round(float(np.sqrt(mse)), 2),
        "r2": round(r2_score(y_test, y_pred), 4),
    }


def evaluate(split: SplitData) -> dict:
    """Evaluate the saved model on the held-out test set and write metrics.json."""
    model = load_joblib(PATHS.model)
    metrics = {"random_forest": compute_metrics(model, split.x_test, split.y_test)}
    save_json(metrics, PATHS.metrics)
    m = metrics["random_forest"]
    logger.info("random_forest | R2=%.4f RMSE=%.0f MAE=%.0f", m["r2"], m["rmse"], m["mae"])
    return metrics
