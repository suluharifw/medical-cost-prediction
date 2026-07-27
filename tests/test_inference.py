"""Tests for the cost predictor (uses the real saved model)."""
import pytest

from medical_cost import Applicant, CostPredictor
from medical_cost.config import PATHS

pytestmark = pytest.mark.skipif(not PATHS.model.exists(), reason="Model artifact missing")


def _applicant(**overrides):
    base = dict(age=45, sex="male", bmi=30, children=2, smoker="yes", region="southeast")
    base.update(overrides)
    return Applicant(**base)


def test_prediction_is_positive_number():
    result = CostPredictor().predict(_applicant())
    assert set(result.as_dict()) == {"predicted_cost"}
    assert result.predicted_cost > 0


def test_smoker_costs_more_than_non_smoker():
    predictor = CostPredictor()
    smoker = predictor.predict(_applicant(smoker="yes"))
    non_smoker = predictor.predict(_applicant(smoker="no"))
    assert smoker.predicted_cost > non_smoker.predicted_cost


def test_invalid_input_rejected():
    with pytest.raises(ValueError):
        _applicant(region="atlantis")
