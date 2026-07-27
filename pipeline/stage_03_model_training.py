"""Stage 03 - Model Training (Random Forest).

Converted from Medical_Cost_Regression.ipynb. Only the deployed model is
trained; the notebook's Linear Regression and Lasso experiments are excluded
because Random Forest gave the best held-out R2.

Run:
    python pipeline/stage_03_model_training.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from medical_cost.data import load_raw  # noqa: E402
from medical_cost.logger import get_logger  # noqa: E402
from medical_cost.training import train_and_persist  # noqa: E402

logger = get_logger("stage_03_training")


def main() -> None:
    train_and_persist(load_raw())
    logger.info("Training complete. Artifacts written to models/.")


if __name__ == "__main__":
    main()
