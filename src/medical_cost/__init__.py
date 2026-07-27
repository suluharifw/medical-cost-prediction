"""Medical cost prediction \u2014 an end-to-end ML package.

Public API::

    from medical_cost import CostPredictor, Applicant

    predictor = CostPredictor()
    result = predictor.predict(Applicant(
        age=45, sex="male", bmi=28.5, children=2, smoker="yes", region="southeast",
    ))
    print(result.as_dict())
"""
from .inference import CostPredictor, Prediction
from .schema import Applicant

__version__ = "1.0.0"
__all__ = ["CostPredictor", "Prediction", "Applicant", "__version__"]
