# Pipeline

The original `Medical_Cost_Regression.ipynb` notebook has been rewritten as
four documented, runnable `.py` stages that import the `medical_cost` package,
so the logic has a single source of truth and the flow is reproducible.

Only the deployed model (Random Forest) is trained. The notebook's Linear
Regression and Lasso experiments were removed — Random Forest gave the best
held-out R² (0.87 vs 0.80).

Run one stage:

```bash
python pipeline/stage_03_model_training.py
```

Run everything in order:

```bash
make pipeline
```

| Stage | Purpose | Output |
|------:|---------|--------|
| 01 | Exploratory analysis | figures in `reports/figures/` |
| 02 | Preprocessing (encoding) | `data/processed/features.csv` |
| 03 | Model training | `models/rf_model.joblib` |
| 04 | Evaluation | `models/metrics.json`, actual-vs-predicted figure |
