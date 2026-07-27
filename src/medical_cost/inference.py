"""Serving-time inference.

:class:`CostPredictor` loads the Random Forest model once and turns a validated
:class:`Applicant` into a predicted annual medical cost. It reuses the same
preprocessing code path as training, so features can never drift.
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from .config import PATHS
from .io import load_joblib
from .logger import get_logger
from .preprocessing import build_feature_matrix
from .schema import Applicant

logger = get_logger(__name__)


@dataclass(frozen=True)
class Prediction:
    """Result of a single inference call."""

    predicted_cost: float   # estimated annual medical charge (USD)

    def as_dict(self) -> dict:
        return {"predicted_cost": self.predicted_cost}


class CostPredictor:
    """Loads the model lazily and predicts medical cost for one applicant."""

    def __init__(self) -> None:
        self._model = None

    def _ensure_loaded(self) -> None:
        if self._model is None:
            self._model = load_joblib(PATHS.model)
            logger.info("Loaded cost predictor model")

    def predict(self, applicant: Applicant) -> Prediction:
        """Predict the annual medical cost for a single validated applicant."""
        self._ensure_loaded()
        features, _ = build_feature_matrix(pd.DataFrame([applicant.to_frame_dict()]))
        cost = float(self._model.predict(features)[0])
        return Prediction(predicted_cost=round(max(cost, 0.0), 2))
