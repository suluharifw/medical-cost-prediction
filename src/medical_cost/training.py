"""Model training: Random Forest regression.

This is the single production pipeline. The notebook's other experiments
(Linear Regression, Lasso) are intentionally omitted \u2014 Random Forest gave the
best held-out R2, so only it is trained and persisted here.
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split

from .config import PATHS, TRAINING
from .io import save_joblib
from .logger import get_logger
from .preprocessing import build_feature_matrix

logger = get_logger(__name__)


@dataclass
class SplitData:
    x_train: pd.DataFrame
    x_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series


def make_split(features: pd.DataFrame, target: pd.Series) -> SplitData:
    """Train/test split with the notebook's seed (random_state=0)."""
    x_train, x_test, y_train, y_test = train_test_split(
        features, target,
        test_size=TRAINING.test_size,
        random_state=TRAINING.random_state,
    )
    return SplitData(x_train, x_test, y_train, y_test)


def train_model(x_train: pd.DataFrame, y_train: pd.Series) -> RandomForestRegressor:
    """Fit the Random Forest regressor."""
    model = RandomForestRegressor(**TRAINING.rf_params)
    model.fit(x_train, y_train)
    logger.info("Trained RandomForestRegressor %s", TRAINING.rf_params)
    return model


def train_and_persist(frame: pd.DataFrame) -> SplitData:
    """Run the full training pipeline and persist the model + feature columns."""
    features, target = build_feature_matrix(frame)
    split = make_split(features, target)
    model = train_model(split.x_train, split.y_train)

    save_joblib(model, PATHS.model)
    save_joblib(list(features.columns), PATHS.feature_columns)
    logger.info("Saved model + feature columns to %s", PATHS.models_dir)
    return split
