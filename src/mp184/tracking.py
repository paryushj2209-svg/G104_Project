"""MLflow experiment tracking and model registry helpers."""

from __future__ import annotations

from pathlib import Path

import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient


class Tracking:
    """Track training runs in SQLite MLflow and manage registered model aliases."""

    def __init__(self, db_path: Path, experiment_name: str, model_name: str):
        self.db_path = db_path.resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.experiment_name = experiment_name
        self.model_name = model_name
        mlflow.set_tracking_uri(f"sqlite:///{self.db_path}")
        mlflow.set_experiment(experiment_name)
        self.client = MlflowClient()

    def _log_sklearn_model(self, model, registered_model_name: str | None = None):
        kwargs = {"sk_model": model, "artifact_path": "model"}
        if registered_model_name is not None:
            kwargs["registered_model_name"] = registered_model_name
        try:
            return mlflow.sklearn.log_model(**kwargs)
        except Exception as exc:
            if "untrusted" not in str(exc).lower():
                raise
            return mlflow.sklearn.log_model(
                **kwargs, serialization_format="cloudpickle"
            )

    def record_run(
        self,
        run_name: str,
        model,
        params: dict[str, object],
        metrics: dict[str, float],
        register: bool = False,
        tags: dict[str, str] | None = None,
    ) -> tuple[str, int | None]:
        with mlflow.start_run(run_name=run_name) as run:
            mlflow.log_params({key: str(value) for key, value in params.items()})
            mlflow.log_metrics({key: float(value) for key, value in metrics.items()})
            mlflow.set_tag("problem_id", "MP184")
            if tags:
                mlflow.set_tags(tags)
            model_info = self._log_sklearn_model(
                model,
                registered_model_name=self.model_name if register else None,
            )
            if not register:
                return run.info.run_id, None

            registered_version = getattr(model_info, "registered_model_version", None)
            if registered_version is None:
                versions = self.client.search_model_versions(
                    f"name='{self.model_name}'"
                )
                registered_version = max(
                    int(candidate.version)
                    for candidate in versions
                    if candidate.run_id == run.info.run_id
                )
            return run.info.run_id, int(registered_version)

    def set_champion(self, version: int) -> None:
        self.client.set_registered_model_alias(
            self.model_name, "champion", str(version)
        )

    def load_champion(self):
        return mlflow.sklearn.load_model(f"models:/{self.model_name}@champion")
