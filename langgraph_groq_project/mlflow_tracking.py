import os
import tempfile
from typing import Any, Dict

import mlflow

from config import MLFLOW_EXPERIMENT_NAME, MLFLOW_TRACKING_URI
from guards import mask_secrets



def setup_mlflow() -> None:
    if MLFLOW_TRACKING_URI:
        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)



def start_run(run_name: str):
    return mlflow.start_run(run_name=run_name)



def log_params(params: Dict[str, Any]) -> None:
    clean_params = {}
    for k, v in params.items():
        value = str(v)
        clean_params[k] = mask_secrets(value)[:500]
    mlflow.log_params(clean_params)



def log_metrics(metrics: Dict[str, float]) -> None:
    for key, value in metrics.items():
        try:
            mlflow.log_metric(key, float(value))
        except Exception:
            pass



def log_text_artifact(text: str, artifact_name: str) -> None:
    clean_text = mask_secrets(text)
    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, artifact_name)
        with open(path, "w", encoding="utf-8") as f:
            f.write(clean_text)
        mlflow.log_artifact(path)