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

The API provides `GET /health` and `POST /predict` on port 8000. Kubernetes
manifests are in `k8s/`.

