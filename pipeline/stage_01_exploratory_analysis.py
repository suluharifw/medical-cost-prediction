"""Stage 01 - Exploratory Data Analysis.

Converted from Medical_Cost_Regression.ipynb (exploration section).

Inspects the dataset and saves distribution / relationship figures to
reports/figures. Downloads the dataset if the local CSV is missing.

Run:
    python pipeline/stage_01_exploratory_analysis.py
"""
from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from medical_cost.config import PATHS  # noqa: E402
from medical_cost.data import load_raw  # noqa: E402
from medical_cost.logger import get_logger  # noqa: E402
from medical_cost.preprocessing import encode  # noqa: E402

logger = get_logger("stage_01_eda")


def _ensure_dataset() -> None:
    if not PATHS.raw_data.exists():
        PATHS.raw_data.parent.mkdir(parents=True, exist_ok=True)
        logger.info("Downloading dataset from %s", PATHS.dataset_url)
        urllib.request.urlretrieve(PATHS.dataset_url, PATHS.raw_data)


def main() -> None:
    _ensure_dataset()
    PATHS.figures_dir.mkdir(parents=True, exist_ok=True)
    df = load_raw()

    # Step 1 - Structure & quality.
    logger.info("Shape: %d rows x %d columns", *df.shape)
    logger.info("Dtypes:\n%s", df.dtypes.to_string())
    logger.info("Missing values:\n%s", df.isna().sum().to_string())
    logger.info("Numeric summary:\n%s", df.describe().round(2).to_string())

    # Step 2 - Target distribution (charges are right-skewed).
    fig, ax = plt.subplots(figsize=(11, 6))
    sns.histplot(df["charges"], kde=True, color="#0EA5A4", ax=ax)
    ax.set_title("Distribution of medical charges")
    fig.tight_layout()
    fig.savefig(PATHS.figures_dir / "01_charges_distribution.png", dpi=120)
    plt.close(fig)

    # Step 3 - Charges by region and sex.
    fig, ax = plt.subplots(figsize=(11, 6))
    sns.barplot(x="region", y="charges", hue="sex", data=df, palette="cool", ax=ax)
    ax.set_title("Average charges by region and sex")
    fig.tight_layout()
    fig.savefig(PATHS.figures_dir / "02_charges_by_region_sex.png", dpi=120)
    plt.close(fig)

    # Step 4 - Smoker is the dominant driver: age/bmi vs charges by smoker.
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    sns.scatterplot(x="age", y="charges", hue="smoker", data=df, palette="Set1", ax=axes[0])
    axes[0].set_title("Age vs charges by smoker")
    sns.scatterplot(x="bmi", y="charges", hue="smoker", data=df, palette="Set2", ax=axes[1])
    axes[1].set_title("BMI vs charges by smoker")
    fig.tight_layout()
    fig.savefig(PATHS.figures_dir / "03_drivers_by_smoker.png", dpi=120)
    plt.close(fig)

    # Step 5 - Correlation heatmap (on encoded data).
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(encode(df).corr(), annot=True, fmt=".2f", cmap="cool", ax=ax)
    ax.set_title("Correlation matrix")
    fig.tight_layout()
    fig.savefig(PATHS.figures_dir / "04_correlation.png", dpi=120)
    plt.close(fig)

    logger.info("Saved 4 EDA figures to %s", PATHS.figures_dir)


if __name__ == "__main__":
    main()
