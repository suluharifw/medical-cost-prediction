"""Flask serving layer for the medical cost predictor.

Thin by design: validate the applicant, delegate to
:class:`medical_cost.CostPredictor`, return JSON with the predicted annual
cost plus lightweight context for the UI.
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

from flask import Flask, jsonify, render_template, request
from flask_cors import CORS

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from medical_cost import Applicant, CostPredictor  # noqa: E402

app = Flask(__name__)
CORS(app)

predictor = CostPredictor()

# Reference points from the training data (USD), used only for UI context.
AVG_COST = 13270.0
SCALE_MAX = 50000.0  # cap for the context bar


def _context(cost: float) -> dict:
    """Return a band label and a 0-100 bar position for the predicted cost."""
    if cost < 8000:
        band, note = "lower", "Below the typical range \u2014 a relatively low-cost profile."
    elif cost < 20000:
        band, note = "moderate", "Around the typical range for this dataset."
    else:
        band, note = "higher", "Well above average \u2014 driven mostly by smoking, age, or BMI."
    position = max(0.0, min(100.0, cost / SCALE_MAX * 100))
    return {"band": band, "note": note, "position": round(position, 1),
            "average": AVG_COST}


@app.get("/")
def index():
    return render_template("index.html")


@app.post("/api/predict")
def predict():
    payload = request.get_json(silent=True)
    if not payload:
        return jsonify({"error": "Request body must be JSON."}), 400
    try:
        applicant = Applicant.from_dict(payload)
    except (KeyError, ValueError) as exc:
        return jsonify({"error": f"Invalid input: {exc}"}), 422

    result = predictor.predict(applicant)
    return jsonify({"predicted_cost": result.predicted_cost, **_context(result.predicted_cost)})


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    app.run(host="0.0.0.0", port=5000, debug=True)
