"""Stage 04 - Evaluation.

Converted from Medical_Cost_Regression.ipynb (evaluation section).

Rebuilds the held-out test split, scores the saved model, writes
models/metrics.json, and saves an actual-vs-predicted figure.

Run:
    python pipeline/stage_04_evaluation.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from medical_cost.config import PATHS  # noqa: E402
from medical_cost.data import load_raw  # noqa: E402
from medical_cost.evaluation import evaluate  # noqa: E402
from medical_cost.io import load_joblib  # noqa: E402
from medical_cost.logger import get_logger  # noqa: E402
from medical_cost.preprocessing import build_feature_matrix  # noqa: E402
from medical_cost.training import make_split  # noqa: E402

logger = get_logger("stage_04_evaluation")


def main() -> None:
    PATHS.figures_dir.mkdir(parents=True, exist_ok=True)

    features, target = build_feature_matrix(load_raw())
    split = make_split(features, target)
    evaluate(split)

    # Actual vs predicted scatter.
    model = load_joblib(PATHS.model)
    y_pred = model.predict(split.x_test)
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(split.y_test, y_pred, alpha=0.6, color="#0EA5A4")
    lo, hi = split.y_test.min(), split.y_test.max()
    ax.plot([lo, hi], [lo, hi], "r--", lw=2)
    ax.set_xlabel("Actual charges")
    ax.set_ylabel("Predicted charges")
    ax.set_title("Random Forest: actual vs predicted")
    fig.tight_layout()
    fig.savefig(PATHS.figures_dir / "05_actual_vs_predicted.png", dpi=120)
    plt.close(fig)
    logger.info("Saved actual-vs-predicted figure to %s", PATHS.figures_dir)


if __name__ == "__main__":
    main()
