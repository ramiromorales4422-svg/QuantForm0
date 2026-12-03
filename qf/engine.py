"""Runs the QuantForm robots on a loaded 1-minute DataFrame (uses research/core)."""
from __future__ import annotations
import os
import sys
import warnings
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "research", "core"))
import htfsweep as HS  # noqa: E402
import exits as E      # noqa: E402

warnings.filterwarnings("ignore")
ROBOTS = {"1h": ("1h", "4h", 1), "2h": ("2h", "8h", 2), "4h": ("4h", "1D", 4)}


def run_robot(m1: pd.DataFrame, robot: str, pip: float = 1e-4, spread_pips: float = 1.0) -> pd.DataFrame:
    """Return one row per completed trade: t (entry time), robot, side, R (after costs)."""
    t1, t2, k = ROBOTS[robot]
    hold = int(7200 * k)
    sp = spread_pips * pip
    X = HS.run(m1, m1, pip, sp, hold=hold, wait=int(240 * k), raw=True, tf1=t1, tf2=t2,
               swing_look=int(60 * 24 * 20 * k), align17=True)
    X = X[~X.atr1.isna() & (X.atr1 > 3 * pip) & X.hi_vol].reset_index(drop=True)
    E.HOLD = hold
    E.CH = max(2, int(300 / k))
    H, L, C = m1.h.values, m1.l.values, m1.c.values
    ok, R = E.evaluate(X.j.values, X.entry.values, X.side.values.astype(float), X.atr1.values,
                       X.travel.values, H, L, C, sp, "D")
    Y = X[ok].copy()
    Y["R"] = R
    Y["robot"] = robot
    return Y[["t", "robot", "side", "R"]].reset_index(drop=True)
