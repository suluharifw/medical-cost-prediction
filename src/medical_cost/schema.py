"""Input schema and validation for a single cost prediction request."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from .config import SCHEMA

Sex = Literal["female", "male"]
Smoker = Literal["no", "yes"]
Region = Literal["northeast", "northwest", "southeast", "southwest"]


@dataclass
class Applicant:
    """A validated insurance applicant ready for feature encoding.

    Raises:
        ValueError: if any field is outside its allowed range or set.
    """

    age: float
    sex: Sex
    bmi: float
    children: int
    smoker: Smoker
    region: Region

    def __post_init__(self) -> None:
        if not 18 <= self.age <= 100:
            raise ValueError("age must be between 18 and 100")
        if self.sex not in SCHEMA.sex_map:
            raise ValueError(f"sex must be one of {tuple(SCHEMA.sex_map)}")
        if not 10 <= self.bmi <= 60:
            raise ValueError("bmi must be between 10 and 60")
        if not 0 <= self.children <= 10:
            raise ValueError("children must be between 0 and 10")
        if self.smoker not in SCHEMA.smoker_map:
            raise ValueError(f"smoker must be one of {tuple(SCHEMA.smoker_map)}")
        if self.region not in SCHEMA.region_map:
            raise ValueError(f"region must be one of {tuple(SCHEMA.region_map)}")

    @classmethod
    def from_dict(cls, payload: dict) -> "Applicant":
        """Build an applicant from a raw request dict, coercing numeric fields."""
        return cls(
            age=float(payload["age"]),
            sex=str(payload["sex"]).lower(),
            bmi=float(payload["bmi"]),
            children=int(float(payload["children"])),
            smoker=str(payload["smoker"]).lower(),
            region=str(payload["region"]).lower(),
        )

    def to_frame_dict(self) -> dict:
        """Return the raw fields as a single-row dict for a DataFrame."""
        return {
            "age": self.age,
            "sex": self.sex,
            "bmi": self.bmi,
            "children": self.children,
            "smoker": self.smoker,
            "region": self.region,
        }
