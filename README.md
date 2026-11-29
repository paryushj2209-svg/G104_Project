# MP184: Jaipur Fulfilment Centre picking time

### Group ID: `G140`
### Problem ID: `MP184`
### Members
- S24CSEU1780 	Shafikhan
- S24CSEU1661 	NishthaPuri
- S24CSEU1637 	SwastiJain
- S24CSEU1640 	ParyushJain
## Reproduce the pipeline

Python 3.12 is used by the container and CI workflow. Install the pinned
dependencies, then run the complete audit, training, monitoring, promotion,
and holdout prediction pipeline from the project root:

```bash
python -m pip install -r requirements.txt
python -m pip install -e .
python -m mp184.pipeline
```

This writes `models/model.joblib`, `mlflow.db`, `reports/findings.yaml`,
`reports/monitoring.json`, and `predictions/holdout_predictions.csv`.
The v1 feature set excludes `pick_time_from_scanner`, which is only known
after picking and is absent from the service request and September holdout.

## Run the API

```bash
docker build -t mp184-api:1.0 .
docker run --rm -p 8000:8000 mp184-api:1.0
```

The API provides `GET /health` and `POST /predict` on port 8000 (with Pydantic validation rejecting `items_in_order > 70`, `picker_exp_months < 0`, or extra fields with HTTP 422, and structured JSON logging to stdout). Kubernetes manifests are in `k8s/` (`mp184-api` Deployment with 3 replicas and `mp184-svc` Service).

## Pipeline Summary
- **Data audit (`src/mp184/data.py`):** Detects `pick_time_from_scanner` leakage, `Morning` `shelf_height_m` cm-to-m unit mixup (`factor: 100`), `999` sentinel values in `order_weight_kg` (40 rows), 54 extra duplicate rows, and `zone_type` spelling variants (3 canonical levels: `ambient`, `chilled`, `bulky`).
- **Tracking & Registry (`mlflow.db`):** Compares `RandomForestRegressor`, `ExtraTreesRegressor`, and `GradientBoostingRegressor` via 5-fold CV with `data_sha256` logged on every run; registers `v1` and retrained `v2` (`mp184-pick-time`), promoting `v2` as `@champion` after check MAE improves from `102.47` to `36.84`.
- **Monitoring (`reports/findings.yaml`):** Most drifted feature is `items_in_order` (PSI `6.217`); worst-served shift on `v1` is `Morning` (MAE `187.28`).

## Run Tests

```bash
python -m pytest -q
```

## Project Layout

- `src/mp184/` — Data auditing/cleaning, modeling, PSI/MAE monitoring, MLflow tracking, and end-to-end pipeline
- `app/main.py` — FastAPI service (`GET /health`, `POST /predict`)
- `tests/` — Pytest API and unit tests (`test_api.py`, `test_pipeline_units.py`, `test_monitoring_and_schema.py`)
- `k8s/` — Kubernetes Deployment (`mp184-api`) and Service (`mp184-svc`)
- `reports/` & `predictions/` — Audited `findings.yaml`, `monitoring.json`, and `holdout_predictions.csv`

