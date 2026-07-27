"""Preprocessing: encode categoricals into the model feature matrix.

The three categorical columns (sex, smoker, region) are label-encoded using
the deterministic maps in :data:`config.SCHEMA`, reproducing the notebook's
LabelEncoder exactly. Because the maps are fixed, training and serving encode
identically without persisting an encoder object.

Note: ``region`` is label-encoded (0-3) as in the original notebook. This
treats a nominal variable as ordinal; the Random Forest tolerates it well.
One-hot encoding would be a reasonable future refinement.
"""
from __future__ import annotations

import pandas as pd

from .config import SCHEMA
from .logger import get_logger

logger = get_logger(__name__)


def encode(frame: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of ``frame`` with categorical columns label-encoded."""
    out = frame.copy()
    out["sex"] = out["sex"].map(SCHEMA.sex_map)
    out["smoker"] = out["smoker"].map(SCHEMA.smoker_map)
    out["region"] = out["region"].map(SCHEMA.region_map)
    return out


def build_feature_matrix(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series | None]:
    """Encode and split into features ``X`` (model order) and target ``y``.

    Returns ``(X, y)`` where ``y`` is ``None`` if the target is absent.
    """
    encoded = encode(frame)
    target = encoded[SCHEMA.target] if SCHEMA.target in encoded.columns else None
    features = encoded.reindex(columns=SCHEMA.feature_order)
    logger.info("Built feature matrix: %d rows x %d features", *features.shape)
    return features, target
