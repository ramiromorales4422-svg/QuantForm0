"""Summarize every logged run in an experiment and deflate the best Sharpe by the number of trials.

    python scripts/report.py --experiment quantform-oos
"""
import argparse, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import mlflow
import numpy as np
import pandas as pd
from qf import metrics as M
from qf.tracking import runs

ap = argparse.ArgumentParser()
ap.add_argument("--experiment", default="quantform")
ap.add_argument("--risk", type=float, default=0.005)
a = ap.parse_args()

R = runs(a.experiment)
if R.empty:
    sys.exit(f"no runs in experiment '{a.experiment}'")
cols = ["tags.mlflow.runName", "metrics.n_trades", "metrics.avg_R", "metrics.t_stat", "metrics.sharpe",
        "metrics.omega", "metrics.max_dd", "metrics.excess_kurtosis"]
print(R[cols].rename(columns=lambda c: c.split(".")[-1]).round(3).to_string(index=False))

# Deflated Sharpe for the best run: trials = all logged runs; SR variance across them (per-day units).
n = len(R)
sr_daily = R["metrics.sharpe"].values / np.sqrt(252)
sr_var = float(np.var(sr_daily, ddof=1)) if n > 1 else 0.0
best = R.loc[R["metrics.sharpe"].idxmax()]
path = mlflow.artifacts.download_artifacts(run_id=best.run_id, artifact_path="trades.csv")
tr = pd.read_csv(path); tr["t"] = pd.to_datetime(tr.t, utc=True)
daily = M.trades_to_daily(tr, a.risk).values
psr = M.probabilistic_sharpe(daily.mean() / daily.std(ddof=1), len(daily),
                             float(pd.Series(daily).skew()), float(pd.Series(daily).kurt() + 3))
dsr = M.deflated_sharpe(daily, n, sr_var) if n > 1 else psr
print(f"\nbest run: {best['tags.mlflow.runName']} | Sharpe {best['metrics.sharpe']:.2f}")
print(f"trials logged: {n} | P(Sharpe > 0) = {psr:.3f} | Deflated Sharpe (vs best of {n} lucky tries) = {dsr:.3f}")
