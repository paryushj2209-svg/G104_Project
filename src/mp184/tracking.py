"""MLflow logging with a SQLite fallback for offline project environments."""

from __future__ import annotations

import json
import sqlite3
import time
import uuid
from pathlib import Path
from urllib.parse import urlparse

import joblib
import sklearn


class Tracking:
    """Record two model runs and register versions with a champion alias."""

    def __init__(self, db_path: Path, experiment_name: str, model_name: str):
        self.db_path = db_path.resolve()
        self.experiment_name = experiment_name
        self.model_name = model_name
        self._mlflow = None
        try:
            import mlflow
            import mlflow.sklearn

            if self.db_path.exists() and self._is_offline_fallback_db():
                # If this project is rerun later with MLflow installed, replace
                # the offline metadata store and let MLflow create its schema.
                self.db_path.unlink()
            mlflow.set_tracking_uri(f"sqlite:///{self.db_path}")
            mlflow.set_experiment(experiment_name)
            self._mlflow = mlflow
        except ImportError:
            self._initialize_fallback_db()

    def _is_offline_fallback_db(self) -> bool:
        if not self.db_path.exists():
            return False
        try:
            with sqlite3.connect(self.db_path) as db:
                row = db.execute("SELECT version_num FROM alembic_version LIMIT 1").fetchone()
            return bool(row and row[0] == "offline-fallback")
        except sqlite3.Error:
            return False

    def _initialize_fallback_db(self) -> None:
        """Create the standard local tracking/registry tables without MLflow installed."""
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.db_path) as db:
            db.executescript(
                """
                PRAGMA foreign_keys = ON;
                CREATE TABLE IF NOT EXISTS experiments (
                    experiment_id INTEGER PRIMARY KEY, name VARCHAR(256) NOT NULL UNIQUE,
                    artifact_location VARCHAR(256), lifecycle_stage VARCHAR(32) NOT NULL
                );
                CREATE TABLE IF NOT EXISTS runs (
                    run_uuid VARCHAR(32) PRIMARY KEY, name VARCHAR(250),
                    source_type VARCHAR(20), source_name VARCHAR(500),
                    entry_point_name VARCHAR(50), user_id VARCHAR(256), status VARCHAR(9),
                    start_time BIGINT, end_time BIGINT, source_version VARCHAR(50),
                    lifecycle_stage VARCHAR(20), artifact_uri VARCHAR(200), experiment_id INTEGER
                );
                CREATE TABLE IF NOT EXISTS metrics (
                    key VARCHAR(250), value FLOAT, timestamp BIGINT, step BIGINT,
                    is_nan INTEGER, run_uuid VARCHAR(32)
                );
                CREATE TABLE IF NOT EXISTS params (
                    key VARCHAR(250), value VARCHAR(500), run_uuid VARCHAR(32)
                );
                CREATE TABLE IF NOT EXISTS tags (
                    key VARCHAR(250), value VARCHAR(5000), run_uuid VARCHAR(32)
                );
                CREATE TABLE IF NOT EXISTS latest_metrics (
                    run_uuid VARCHAR(32), key VARCHAR(250), value FLOAT,
                    timestamp BIGINT, step BIGINT, is_nan INTEGER
                );
                CREATE TABLE IF NOT EXISTS registered_models (
                    name VARCHAR(256) PRIMARY KEY, creation_timestamp BIGINT,
                    last_updated_timestamp BIGINT, description TEXT
                );
                CREATE TABLE IF NOT EXISTS model_versions (
                    name VARCHAR(256), version INTEGER, creation_timestamp BIGINT,
                    last_updated_timestamp BIGINT, current_stage VARCHAR(20),
                    description TEXT, user_id VARCHAR(256), run_id VARCHAR(32),
                    source VARCHAR(500), run_link VARCHAR(500), status VARCHAR(20),
                    status_message VARCHAR(500)
                );
                CREATE TABLE IF NOT EXISTS model_version_tags (
                    name VARCHAR(256), version INTEGER, key VARCHAR(250), value VARCHAR(5000)
                );
                CREATE TABLE IF NOT EXISTS registered_model_tags (
                    name VARCHAR(256), key VARCHAR(250), value VARCHAR(5000)
                );
                CREATE TABLE IF NOT EXISTS registered_model_aliases (
                    name VARCHAR(256), alias VARCHAR(256), version INTEGER,
                    PRIMARY KEY (name, alias)
                );
                CREATE TABLE IF NOT EXISTS alembic_version (version_num VARCHAR(32) NOT NULL);
                """
            )
            db.execute(
                "INSERT OR IGNORE INTO experiments VALUES (0, ?, ?, 'active')",
                (
                    self.experiment_name,
                    (self.db_path.parent / "mlruns" / "0").resolve().as_uri(),
                ),
            )
            db.execute(
                "INSERT OR IGNORE INTO registered_models VALUES (?, ?, ?, ?)",
                (self.model_name, int(time.time() * 1000), int(time.time() * 1000), "MP184 pick-time champion"),
            )
            if db.execute("SELECT COUNT(*) FROM alembic_version").fetchone()[0] == 0:
                # MLflow upgrades this marker when its own migrations run. The
                # fallback DB is for readable local provenance in offline runs.
                db.execute("INSERT INTO alembic_version VALUES ('offline-fallback')")

    def record_run(
        self,
        run_name: str,
        model,
        params: dict[str, object],
        metrics: dict[str, float],
        version: int,
    ) -> tuple[str, int]:
        if self._mlflow is not None:
            return self._record_mlflow_run(run_name, model, params, metrics)
        return self._record_fallback_run(run_name, model, params, metrics, version)

    def _record_mlflow_run(self, run_name, model, params, metrics) -> tuple[str, int]:
        import mlflow.sklearn
        from mlflow.tracking import MlflowClient

        with self._mlflow.start_run(run_name=run_name) as run:
            self._mlflow.log_params({key: str(value) for key, value in params.items()})
            self._mlflow.log_metrics({key: float(value) for key, value in metrics.items()})
            self._mlflow.set_tag("problem_id", "MP184")
            model_info = mlflow.sklearn.log_model(
                sk_model=model,
                artifact_path="model",
                registered_model_name=self.model_name,
            )
            registered_version = getattr(model_info, "registered_model_version", None)
            if registered_version is None:
                versions = MlflowClient().search_model_versions(
                    f"name='{self.model_name}'"
                )
                registered_version = max(
                    int(candidate.version)
                    for candidate in versions
                    if candidate.run_id == run.info.run_id
                )
            return run.info.run_id, int(registered_version)

    def _record_fallback_run(self, run_name, model, params, metrics, version) -> tuple[str, int]:
        run_id = uuid.uuid4().hex
        now = int(time.time() * 1000)
        artifact_dir = self.db_path.parent / "mlruns" / "0" / run_id / "artifacts"
        artifact_dir.mkdir(parents=True, exist_ok=True)
        model_dir = artifact_dir / "model"
        model_dir.mkdir(parents=True, exist_ok=True)
        artifact_path = model_dir / "model.pkl"
        joblib.dump(model, artifact_path, compress=3)
        artifact_uri = artifact_dir.resolve().as_uri()
        model_uri = model_dir.resolve().as_uri()
        (model_dir / "MLmodel").write_text(
            "artifact_path: model\n"
            "flavors:\n"
            "  python_function:\n"
            "    env: conda.yaml\n"
            "    loader_module: mlflow.sklearn\n"
            "    model_path: model.pkl\n"
            "    python_version: '3.12'\n"
            "  sklearn:\n"
            "    pickled_model: model.pkl\n"
            "    serialization_format: pickle\n"
            f"    sklearn_version: '{sklearn.__version__}'\n"
            "mlflow_version: '2.20.3'\n",
            encoding="utf-8",
        )
        (model_dir / "conda.yaml").write_text(
            "channels:\n- defaults\ndependencies:\n"
            "- python=3.12\n- pip\n- pip:\n"
            "  - mlflow==2.20.3\n"
            "  - scikit-learn==1.9.1\n"
            "  - pandas==2.2.3\n"
            "  - numpy==2.5.4\n"
            "  - joblib==1.6.0\n",
            encoding="utf-8",
        )
        with sqlite3.connect(self.db_path) as db:
            next_version = int(
                db.execute(
                    "SELECT COALESCE(MAX(version), 0) + 1 FROM model_versions WHERE name = ?",
                    (self.model_name,),
                ).fetchone()[0]
            )
            db.execute(
                "INSERT INTO runs VALUES (?, ?, 'LOCAL', ?, NULL, ?, 'FINISHED', ?, ?, NULL, 'active', ?, 0)",
                (run_id, run_name, run_name, "codex", now, now, artifact_uri),
            )
            db.executemany(
                "INSERT INTO params VALUES (?, ?, ?)",
                [(str(k), str(v)[:500], run_id) for k, v in params.items()],
            )
            db.executemany(
                "INSERT INTO metrics VALUES (?, ?, ?, 0, 0, ?)",
                [(str(k), float(v), now, run_id) for k, v in metrics.items()],
            )
            db.executemany(
                "INSERT INTO latest_metrics VALUES (?, ?, ?, ?, 0, 0)",
                [(run_id, str(k), float(v), now) for k, v in metrics.items()],
            )
            db.executemany(
                "INSERT INTO tags VALUES (?, ?, ?)",
                [("problem_id", "MP184", run_id), ("source", run_name, run_id)],
            )
            db.execute(
                "INSERT INTO model_versions VALUES (?, ?, ?, ?, 'None', ?, ?, ?, ?, NULL, 'READY', NULL)",
                (
                    self.model_name,
                    next_version,
                    now,
                    now,
                    f"{run_name} model",
                    "codex",
                    run_id,
                    model_uri,
                ),
            )
        return run_id, next_version

    def set_champion(self, version: int) -> None:
        if self._mlflow is not None:
            from mlflow.tracking import MlflowClient

            MlflowClient().set_registered_model_alias(self.model_name, "champion", str(version))
            return
        with sqlite3.connect(self.db_path) as db:
            db.execute(
                "INSERT OR REPLACE INTO registered_model_aliases VALUES (?, 'champion', ?)",
                (self.model_name, version),
            )

    def load_champion(self):
        if self._mlflow is not None:
            return self._mlflow.sklearn.load_model(
                f"models:/{self.model_name}@champion"
            )
        with sqlite3.connect(self.db_path) as db:
            row = db.execute(
                "SELECT model_versions.source FROM registered_model_aliases "
                "JOIN model_versions USING (name, version) "
                "WHERE registered_model_aliases.name = ? "
                "AND registered_model_aliases.alias = 'champion'",
                (self.model_name,),
            ).fetchone()
        if row is None:
            raise RuntimeError("The registered model has no @champion alias")
        model_dir = Path(urlparse(row[0]).path)
        return joblib.load(model_dir / "model.pkl")

