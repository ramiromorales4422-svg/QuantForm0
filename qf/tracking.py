"""MLflow helpers: every backtest becomes a logged run, so the number of trials is never forgotten."""
from __future__ import annotations
import os
import tempfile
import mlflow
import pandas as pd

mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))


def log_backtest(experiment: str, params: dict, metrics: dict, trades: pd.DataFrame, run_name: str | None = None) -> str:
    mlflow.set_experiment(experiment)
    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_params(params)
        mlflow.log_metrics({k: float(v) for k, v in metrics.items()})
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "trades.csv")
            trades.to_csv(p, index=False)
            mlflow.log_artifact(p)
        return run.info.run_id


def runs(experiment: str) -> pd.DataFrame:
    exp = mlflow.get_experiment_by_name(experiment)
    if exp is None:
        return pd.DataFrame()
    return mlflow.search_runs(experiment_ids=[exp.experiment_id])
