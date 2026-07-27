"""Stage 02 - Preprocessing (encoding).

Converted from Medical_Cost_Regression.ipynb (preprocessing section).

Label-encodes the categorical columns and writes the model-ready feature
matrix to data/processed/features.csv.

Run:
    python pipeline/stage_02_preprocessing.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from medical_cost.config import PATHS  # noqa: E402
from medical_cost.data import load_raw  # noqa: E402
from medical_cost.logger import get_logger  # noqa: E402
from medical_cost.preprocessing import build_feature_matrix  # noqa: E402

logger = get_logger("stage_02_preprocessing")


def main() -> None:
    features, target = build_feature_matrix(load_raw())
    logger.info("Feature matrix: %d rows x %d features", *features.shape)

    PATHS.processed_dir.mkdir(parents=True, exist_ok=True)
    combined = features.copy()
    combined["charges"] = target.values
    combined.to_csv(PATHS.processed_data, index=False)
    logger.info("Saved feature matrix -> %s", PATHS.processed_data)


if __name__ == "__main__":
    main()
