"""Reproduce every out-of-sample number in the README from results/out_of_sample_trades.csv.
No price data needed.

    python scripts/reproduce_tables.py            # tables
    python scripts/reproduce_tables.py --charts   # also writes docs/*.png
"""
import argparse, os
import numpy as np
import pandas as pd
import statsmodels.api as sm

ROOT = os.path.join(os.path.dirname(__file__), "..")
CSV = os.path.join(ROOT, "results", "out_of_sample_trades.csv")


def load():
    A = pd.read_csv(CSV)
    A["t"] = pd.to_datetime(A.t)
    A["month"] = A.t.dt.to_period("M").astype(str)
    A["era"] = pd.cut(A.t.dt.year, [1999, 2007, 2014, 2027], labels=["2000-07", "2008-14", "2015-26"])
    return A


def stats(R: pd.Series, groups: pd.Series) -> dict:
    """Mean R, naive t (assumes independent trades) and t clustered by calendar month
    (allows trades in the same month, across all pairs, to be correlated)."""
    n = len(R)
    naive = R.mean() / R.std(ddof=1) * np.sqrt(n)
    fit = sm.OLS(R.values, np.ones(n)).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(groups)[0]})
    return {"n": n, "avg_R": R.mean(), "t_naive": naive, "t_clustered": fit.tvalues[0]}


def bootstrap_ci(A, block_months=6, reps=5000, seed=0):
    """Moving-block bootstrap over calendar months: resamples whole 6-month stretches of all pairs together."""
    M = A.groupby("month").agg(s=("R", "sum"), n=("R", "size"))
    s, n = M.s.values, M.n.values
    K = len(s); rng = np.random.default_rng(seed); est = []
    for _ in range(reps):
        starts = rng.integers(0, K, size=K // block_months + 1)
        idx = np.concatenate([(np.arange(block_months) + i) % K for i in starts])[:K]
        est.append(s[idx].sum() / n[idx].sum())
    return np.percentile(est, [2.5, 97.5])


def tables(A):
    rows = {"ALL": stats(A.R, A.month)}
    for key in ("pair", "robot", "era"):
        for k, g in A.groupby(key, observed=True):
            rows[f"{key}:{k}"] = stats(g.R, g.month)
    return pd.DataFrame(rows).T


def charts(A, outdir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    blue, ink, mute = "#257de0", "#191919", "#666666"
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#cccccc", "axes.labelcolor": mute, "xtick.color": mute, "ytick.color": mute})
    os.makedirs(outdir, exist_ok=True)
    A = A.sort_values("t").reset_index(drop=True)

    # 1. cumulative R by trade number, era boundaries marked
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(A.R.cumsum().values, color=blue, lw=2)
    for y in (2008, 2015):
        i = (A.t.dt.year < y).sum(); ax.axvline(i, color="#bbbbbb", ls="--", lw=1)
    for (lo, hi), lab in zip([(0, 2008), (2008, 2015), (2015, 2027)], ["2000-07", "2008-14", "2015-26"]):
        g = A[(A.t.dt.year >= lo) & (A.t.dt.year < hi)] if lo else A[A.t.dt.year < hi]
        ax.text(g.index.values.mean(), A.R.cumsum().max() * 1.06, f"{lab}\n{g.R.mean():+.2f}R/trade", ha="center", color=ink, fontsize=10)
    ax.set_ylim(top=A.R.cumsum().max() * 1.2)
    ax.set_xlabel("out-of-sample trade number (chronological)"); ax.set_ylabel("cumulative R")
    ax.set_title("Cumulative R, all out-of-sample trades", loc="left", color=ink, pad=14)
    fig.tight_layout(); fig.savefig(os.path.join(outdir, "equity_by_trade.png"), dpi=160); plt.close(fig)

    # 2. rolling expectancy (500-trade window)
    fig, ax = plt.subplots(figsize=(9, 3.8))
    roll = A.set_index("t").R.rolling(500).mean()
    ax.plot(roll.index, roll.values, color=blue, lw=2); ax.axhline(0, color="#999999", lw=1)
    ax.set_ylabel("avg R per trade"); ax.set_title("Rolling expectancy (last 500 trades)", loc="left", color=ink)
    fig.tight_layout(); fig.savefig(os.path.join(outdir, "rolling_expectancy.png"), dpi=160); plt.close(fig)

    # 3. by pair with month-clustered 95% intervals
    T = tables(A); P = T[T.index.str.startswith("pair:")]
    se = P.avg_R / P.t_clustered
    fig, ax = plt.subplots(figsize=(9, 3.8))
    names = [i.split(":")[1] for i in P.index]
    ax.bar(names, P.avg_R, color=blue, width=0.6, yerr=1.96 * se, capsize=4, ecolor=mute)
    ax.axhline(0, color="#999999", lw=1); ax.set_ylabel("avg R per trade")
    ax.set_title("Out-of-sample result by pair (95% interval, month-clustered)", loc="left", color=ink)
    fig.tight_layout(); fig.savefig(os.path.join(outdir, "by_pair.png"), dpi=160); plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--charts", action="store_true"); a = ap.parse_args()
    A = load()
    pd.set_option("display.width", 120)
    print(tables(A).round({"avg_R": 3, "t_naive": 1, "t_clustered": 1}).astype({"n": int}).to_string())
    lo, hi = bootstrap_ci(A)
    print(f"\nmean R per trade, 95% block-bootstrap CI (6-month blocks): [{lo:.3f}, {hi:.3f}]")
    yr = A.t.dt.year + A.t.dt.dayofyear / 365
    z = (yr - yr.mean()) / yr.std()
    fit = sm.OLS(A.R.values, sm.add_constant(z.values)).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(A.month)[0]})
    print(f"time trend in R (per 1 sd of time, month-clustered): {fit.params[1]:+.3f} (t {fit.tvalues[1]:+.1f})")
    if a.charts:
        charts(A, os.path.join(ROOT, "docs")); print("charts written to docs/")
