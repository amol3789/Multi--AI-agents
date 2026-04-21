# MLflow setup and tracing helpers

"""
mlflow_tracking.py

Basic MLflow setup for:
- experiment tracking
- params
- metrics
- artifacts / text logging

Install:
    pip install mlflow
"""

import time
import mlflow


def setup_mlflow(experiment_name: str = "augenproject") -> None:
    """
    Set MLflow experiment name.
    """
    mlflow.set_experiment(experiment_name)


def start_run(run_name: str):
    """
    Start MLflow run.
    """
    return mlflow.start_run(run_name=run_name)


def log_config(params: dict) -> None:
    """
    Log config parameters to MLflow.
    """
    for k, v in params.items():
        mlflow.log_param(k, v)


def log_metrics(latency_seconds: float, attempt: int) -> None:
    """
    Log metrics to MLflow.
    """
    mlflow.log_metric("latency_seconds", latency_seconds)
    mlflow.log_metric("attempt", attempt)


def log_text_artifact(text: str, artifact_file: str) -> None:
    """
    Log text content as artifact.
    """
    mlflow.log_text(text, artifact_file)


def timed_call(func, *args, **kwargs):
    """
    Utility to time a function call.
    """
    start = time.time()
    result = func(*args, **kwargs)
    end = time.time()
    return result, end - start