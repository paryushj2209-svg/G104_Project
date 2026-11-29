"""End-to-end data audit, monitoring, model promotion, and holdout scoring."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.model_selection import cross_val_score
import yaml

from .data import (
    FEATURE_COLUMNS,
    TARGET,
    audit_data_issues,
    clean_frame,
    clean_training_frame,
    numeric_feature_view,
)
from .modeling import fit_model, make_model, predict
from .monitoring import chronological_check_split, mae, mae_by_group, psi_by_feature
from .tracking import Tracking


def _absolute(root: Path, path: str) -> Path:
    return (root / path).resolve()


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(config_path: Path) -> dict[str, object]:
    root = config_path.resolve().parent
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    paths = config["paths"]
    train_path = _absolute(root, paths["train"])
    data_sha256 = _file_sha256(train_path)

    raw_train = pd.read_csv(train_path)
    raw_later = pd.read_csv(_absolute(root, paths["later"]))
    raw_holdout = pd.read_csv(_absolute(root, paths["holdout"]))

    issues = audit_data_issues(raw_train, raw_holdout)
    train = clean_training_frame(raw_train)
    later = clean_frame(raw_later)
    holdout = clean_frame(raw_holdout)

    psi = psi_by_feature(numeric_feature_view(train), numeric_feature_view(later))
    most_drifted = max(psi, key=psi.get)

    settings = config["model"]
    random_state = int(settings["random_state"])
    cv_folds = int(settings.get("cv_folds", 5))
    candidates = settings["candidates"]

    experiment_name = config["tracking"]["experiment_name"]
    model_name = config["tracking"]["registered_model_name"]
    db_path = _absolute(root, paths["mlflow_db"])
    if db_path.exists():
        db_path.unlink()
    tracker = Tracking(db_path, experiment_name, model_name)

    best_candidate: dict[str, object] | None = None
    best_cv_mae = float("inf")
    candidate_results: list[dict[str, object]] = []

    for candidate in candidates:
        cand_name = str(candidate["name"])
        estimator = str(candidate["estimator"])
        hyperparams = {
            k: v for k, v in candidate.items() if k not in {"name", "estimator"}
        }
        cv_pipeline = make_model(
            estimator=estimator, random_state=random_state, **hyperparams
        )
        scores = cross_val_score(
            cv_pipeline,
            train[FEATURE_COLUMNS],
            train[TARGET],
            cv=cv_folds,
            scoring="neg_mean_absolute_error",
        )
        cv_mae = float(-scores.mean())
        fitted_candidate = fit_model(
            train, estimator=estimator, random_state=random_state, **hyperparams
        )
        cand_run_id, _ = tracker.record_run(
            f"candidate-{cand_name}",
            fitted_candidate,
            {
                "data_sha256": data_sha256,
                "stage": "candidate_cv",
                "estimator": estimator,
                "training_rows": len(train),
                "cv_folds": cv_folds,
                "random_state": random_state,
                **hyperparams,
            },
            {"mae_cv": cv_mae},
            register=False,
        )
        candidate_results.append(
            {"name": cand_name, "estimator": estimator, "mae_cv": cv_mae, "run_id": cand_run_id}
        )
        if cv_mae < best_cv_mae:
            best_cv_mae = cv_mae
            best_candidate = {
                "name": cand_name,
                "estimator": estimator,
                "hyperparams": hyperparams,
            }

    assert best_candidate is not None
    win_estimator = str(best_candidate["estimator"])
    win_params = dict(best_candidate["hyperparams"])

    v1 = fit_model(train, estimator=win_estimator, random_state=random_state, **win_params)
    later_predictions = predict(v1, later)
    by_group = mae_by_group(later, later_predictions)
    worst_group = max(by_group, key=by_group.get)

    later_fit, check = chronological_check_split(
        later, train_fraction=float(config["monitoring"]["later_train_fraction"])
    )
    combined = pd.concat([train, later_fit], ignore_index=True)
    v2 = fit_model(combined, estimator=win_estimator, random_state=random_state, **win_params)
    v1_check_mae = mae(check[TARGET], predict(v1, check))
    v2_check_mae = mae(check[TARGET], predict(v2, check))
    promotes = v2_check_mae <= v1_check_mae * (
        1.0 - float(config["monitoring"]["promotion_threshold"])
    )
    decision = "promote" if promotes else "keep"

    v1_metrics = {
        "mae_cv": best_cv_mae,
        "mae_later": mae(later[TARGET], later_predictions),
    }
    v1_metrics.update({f"mae_later_{key.lower()}": value for key, value in by_group.items()})
    v2_metrics = {"mae_check": v2_check_mae, "mae_v1_check": v1_check_mae}

    v1_run_id, v1_version = tracker.record_run(
        "v1",
        v1,
        {
            "data_sha256": data_sha256,
            "stage": "v1_baseline",
            "estimator": win_estimator,
            "training_rows": len(train),
            "random_state": random_state,
            **win_params,
        },
        v1_metrics,
        register=True,
    )
    v2_run_id, v2_version = tracker.record_run(
        "v2",
        v2,
        {
            "data_sha256": data_sha256,
            "stage": "v2_retrain",
            "estimator": win_estimator,
            "training_rows": len(combined),
            "random_state": random_state,
            **win_params,
        },
        v2_metrics,
        register=True,
    )
    assert v1_version is not None and v2_version is not None
    champion_version = v2_version if promotes else v1_version
    tracker.set_champion(champion_version)
    champion = tracker.load_champion()

    artifact_path = _absolute(root, paths["model"])
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(champion, artifact_path, compress=3)
    predictions = predict(champion, holdout)
    output_path = _absolute(root, paths["predictions"])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"record_id": raw_holdout["record_id"], "prediction": predictions}).to_csv(
        output_path, index=False
    )

    findings = yaml.safe_load(_absolute(root, paths["findings"]).read_text(encoding="utf-8"))
    findings["data_issues"] = issues
    findings["tracking"] = {
        "experiment_name": experiment_name,
        "best_run_id": v1_run_id,
        "registered_model_name": model_name,
        "champion_version": champion_version,
    }
    findings["monitoring"] = {
        "psi": {key: round(value, 8) for key, value in psi.items()},
        "most_drifted_feature": most_drifted,
        "mae_by_group": {key: round(value, 8) for key, value in by_group.items()},
        "worst_served_group": worst_group,
        "mae_v1_on_check": round(v1_check_mae, 8),
        "mae_v2_on_check": round(v2_check_mae, 8),
        "decision": decision,
    }
    report_yaml = yaml.safe_dump(findings, sort_keys=False, allow_unicode=True)
    findings_path = _absolute(root, paths["findings"])
    findings_path.write_text(report_yaml, encoding="utf-8")
    report_copy = _absolute(root, paths["findings_copy"])
    report_copy.parent.mkdir(parents=True, exist_ok=True)
    report_copy.write_text(report_yaml, encoding="utf-8")

    metrics = {
        "data_sha256": data_sha256,
        "rows_train_raw": len(raw_train),
        "rows_train_clean": len(train),
        "rows_later": len(later),
        "rows_check": len(check),
        "candidates": candidate_results,
        "selected_v1_estimator": win_estimator,
        "psi": psi,
        "most_drifted_feature": most_drifted,
        "mae_by_group": by_group,
        "worst_served_group": worst_group,
        "mae_v1_on_check": v1_check_mae,
        "mae_v2_on_check": v2_check_mae,
        "decision": decision,
        "champion_version": champion_version,
        "v1_run_id": v1_run_id,
        "v2_run_id": v2_run_id,
    }
    report_json = _absolute(root, paths["metrics_report"])
    report_json.parent.mkdir(parents=True, exist_ok=True)
    report_json.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("params.yaml"))
    args = parser.parse_args()
    print(json.dumps(run(args.config), indent=2))


if __name__ == "__main__":
    main()
