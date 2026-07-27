"""Tests for encoding and feature-matrix assembly."""
import pandas as pd

from medical_cost.config import SCHEMA
from medical_cost.preprocessing import build_feature_matrix, encode


def _sample():
    return pd.DataFrame({
        "age": [19, 45], "sex": ["female", "male"], "bmi": [27.9, 30.0],
        "children": [0, 2], "smoker": ["yes", "no"],
        "region": ["southwest", "northeast"], "charges": [16884.9, 8240.0],
    })


def test_encode_maps_categories():
    out = encode(_sample())
    assert out["sex"].tolist() == [0, 1]
    assert out["smoker"].tolist() == [1, 0]
    assert out["region"].tolist() == [3, 0]  # southwest=3, northeast=0


def test_feature_matrix_shape_and_order():
    X, y = build_feature_matrix(_sample())
    assert list(X.columns) == list(SCHEMA.feature_order)
    assert X.shape == (2, 6)
    assert y.tolist() == [16884.9, 8240.0]
