"""Project configuration.

Paths, feature definitions, category encodings, and training hyper-parameters,
derived from the Medical Cost Regression notebook and the deployed model.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

ROOT_DIR: Path = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Paths:
    root: Path = ROOT_DIR
    raw_data: Path = ROOT_DIR / "data" / "raw" / "insurance.csv"
    processed_dir: Path = ROOT_DIR / "data" / "processed"
    processed_data: Path = ROOT_DIR / "data" / "processed" / "features.csv"

    models_dir: Path = ROOT_DIR / "models"
    model: Path = ROOT_DIR / "models" / "rf_model.joblib"
    feature_columns: Path = ROOT_DIR / "models" / "feature_columns.joblib"
    metrics: Path = ROOT_DIR / "models" / "metrics.json"

    reports_dir: Path = ROOT_DIR / "reports"
    figures_dir: Path = ROOT_DIR / "reports" / "figures"

    dataset_url: str = (
        "https://raw.githubusercontent.com/stedy/"
        "Machine-Learning-with-R-datasets/master/insurance.csv"
    )


@dataclass(frozen=True)
class Schema:
    target: str = "charges"

    # Final feature order fed to the model (after encoding).
    feature_order: tuple[str, ...] = (
        "age", "sex", "bmi", "children", "smoker", "region",
    )

    # Deterministic category -> code maps (alphabetical, matching the
    # LabelEncoder used in the notebook). Kept here so serving encodes exactly
    # as training did, without needing to persist an encoder object.
    sex_map: dict = field(default_factory=lambda: {"female": 0, "male": 1})
    smoker_map: dict = field(default_factory=lambda: {"no": 0, "yes": 1})
    region_map: dict = field(default_factory=lambda: {
        "northeast": 0, "northwest": 1, "southeast": 2, "southwest": 3,
    })


@dataclass(frozen=True)
class TrainingConfig:
    random_state: int = 0
    test_size: float = 0.20
    rf_params: dict = field(default_factory=lambda: {
        "n_estimators": 100,
        "random_state": 0,
    })


PATHS = Paths()
SCHEMA = Schema()
TRAINING = TrainingConfig()
