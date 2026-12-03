"""Run QuantForm robots on one pair and log the result to MLflow.

    python scripts/run_backtest.py --pair GBPUSD --start 2006-01-01 --end 2016-01-01 \
        --robots 1h,2h,4h --spread 1.0 --experiment quantform-oos
"""
import argparse, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import pandas as pd
from qf.data import load_m1
from qf.engine import run_robot
from qf import metrics as M
from qf.tracking import log_backtest

ap = argparse.ArgumentParser()
ap.add_argument("--pair", required=True)
ap.add_argument("--start"); ap.add_argument("--end")
ap.add_argument("--robots", default="1h,2h,4h")
ap.add_argument("--spread", type=float, default=1.0, help="cost per trade in pips")
ap.add_argument("--pip", type=float, default=None)
ap.add_argument("--risk", type=float, default=0.005)
ap.add_argument("--experiment", default="quantform")
a = ap.parse_args()
pip = a.pip or (0.01 if a.pair.endswith("JPY") else 1e-4)

t0 = time.time()
m1 = load_m1(a.pair, a.start, a.end)
print(f"loaded {len(m1):,} bars in {time.time()-t0:.1f}s")
trades = pd.concat([run_robot(m1, r, pip, a.spread) for r in a.robots.split(",")], ignore_index=True)
if a.start: trades = trades[pd.to_datetime(trades.t) >= pd.Timestamp(a.start, tz="America/New_York")]
daily = M.trades_to_daily(trades, a.risk)
R = trades.R.values
met = {"n_trades": len(R), "avg_R": R.mean(), "t_stat": R.mean() / R.std(ddof=1) * np.sqrt(len(R)),
       "win_rate": (R > 0).mean(), **M.summary(daily)}
params = {"pair": a.pair, "start": a.start, "end": a.end, "robots": a.robots, "spread_pips": a.spread, "risk": a.risk}
rid = log_backtest(a.experiment, params, met, trades, run_name=f"{a.pair}-{a.robots}")
print(f"run {rid[:8]} | " + " | ".join(f"{k} {v:.3f}" if isinstance(v, float) else f"{k} {v}" for k, v in met.items()))
