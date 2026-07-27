<h1 align="center">Medical Cost Prediction</h1>

<p align="center">
Developed by <b>Suluh Arif Wibowo</b>
</p>

<p align="center">
  <em>An end-to-end machine-learning project — from raw data to a deployed, interactive web app.</em>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.10+-3776AB.svg?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/scikit--learn-1.3+-F7931E.svg?logo=scikitlearn&logoColor=white" alt="scikit-learn">
  <img src="https://img.shields.io/badge/Flask-3.0-000000.svg?logo=flask&logoColor=white" alt="Flask">
  <img src="https://img.shields.io/badge/tests-passing-0d9668.svg" alt="Tests">
  <img src="https://img.shields.io/badge/license-MIT-0d9668.svg" alt="License">
</p>

A Random Forest model predicts a person's annual medical charges from their
age, sex, BMI, number of children, smoking status, and region. The repository
is organised the way a small production ML project would be: a reusable package
under `src/`, a documented, reproducible pipeline under `pipeline/`, a thin
Flask serving layer under `app/`, and tests.

---

## Highlights

- **Clean package** (`medical_cost`) with typed functions, docstrings, logging, and input validation.
- **Reproducible pipeline** — the original notebook is rewritten as four documented, runnable stages.
- **Interactive web app** — a modern single-page UI with an animated cost readout and a where-you-fall scale.
- **Tested & containerised** — a `pytest` suite and a `Dockerfile`.

---

## Project structure

```
medical-cost-prediction/
├── src/medical_cost/          # the reusable package (all ML logic)
│   ├── config.py              # paths, feature order, category maps, hyper-params
│   ├── data.py                # dataset loading
│   ├── preprocessing.py       # label-encoding -> 6-feature matrix
│   ├── training.py            # Random Forest regressor
│   ├── evaluation.py          # regression metrics (MAE, RMSE, R2)
│   ├── inference.py           # CostPredictor used by the app
│   ├── schema.py              # Applicant validation
│   └── io.py · logger.py      # artifact I/O and logging
├── pipeline/                  # notebook rewritten as documented stages
│   ├── stage_01_exploratory_analysis.py
│   ├── stage_02_preprocessing.py
│   ├── stage_03_model_training.py
│   └── stage_04_evaluation.py
├── app/                       # Flask serving layer
│   ├── app.py
│   ├── templates/index.html
│   └── static/ (css, js)
├── models/                    # model + feature columns + metrics.json
├── data/{raw,processed}/      # dataset in, generated features out
├── reports/figures/           # EDA & evaluation plots
├── tests/                     # pytest suite
└── docs/
```

---

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev,notebooks]"

# (Optional) reproduce everything from raw data
make pipeline        # eda -> preprocess -> train -> evaluate

# Run the web app  ->  http://127.0.0.1:5000
make serve
```

Pre-trained artifacts ship in `models/`, so the app runs without retraining.

### Docker

```bash
make docker          # build + run on :5000
```

---

## The pipeline

Each stage is an independently runnable script that documents its step and
delegates the heavy lifting to the package. Only the deployed model (Random
Forest) is trained — the notebook's Linear Regression and Lasso experiments
were removed.

| Stage | Script | What it does |
|------:|--------|--------------|
| 01 | `stage_01_exploratory_analysis.py` | Structure, distributions, smoker-driven relationships, correlation |
| 02 | `stage_02_preprocessing.py` | Label-encode sex / smoker / region |
| 03 | `stage_03_model_training.py` | Train the Random Forest regressor |
| 04 | `stage_04_evaluation.py` | Metrics + actual-vs-predicted figure |

---

## Model & results

**RandomForestRegressor** (`n_estimators=100`, `random_state=0`). Evaluated on
the held-out test set (20%):

| Metric | Score |
|--------|:-----:|
| R² | **0.871** |
| RMSE | 4,535 |
| MAE | 2,687 |

For comparison, the notebook's Linear Regression and Lasso both scored R² ≈ 0.80,
so Random Forest was chosen for deployment. Full numbers are in
[`models/metrics.json`](models/metrics.json). Smoking is by far the strongest
cost driver, followed by age and BMI.

### Features (6)

`age`, `sex`, `bmi`, `children`, `smoker`, `region`. The three categoricals are
label-encoded via fixed maps in `config.py` (so serving encodes exactly as
training did). `region` is label-encoded as in the original notebook; one-hot
encoding would be a reasonable future refinement.

---

## Using the package

```python
from medical_cost import CostPredictor, Applicant

predictor = CostPredictor()
result = predictor.predict(Applicant(
    age=45, sex="male", bmi=28.5, children=2, smoker="yes", region="southeast",
))
print(result.as_dict())   # {'predicted_cost': 44896.53}
```

### Web API

```bash
curl -X POST http://127.0.0.1:5000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"age":45,"sex":"male","bmi":28.5,"children":2,"smoker":"yes","region":"southeast"}'
```

---

## Dataset

The public **Medical Cost Personal** dataset (1,338 rows). Stage 01 downloads it
automatically if `data/raw/insurance.csv` is missing. See
[`data/README.md`](data/README.md) for the schema.

---

## Testing & linting

```bash
make test     # pytest
make lint     # ruff
```

---

## License

Released under the [MIT License](LICENSE).

## Author

Suluh Arif Wibowo

- Machine Learning Engineer
- Email: suluharif.w@gmail.com
- GitHub: https://github.com/suluharifw
- LinkedIn: https://linkedin.com/suluharifw
