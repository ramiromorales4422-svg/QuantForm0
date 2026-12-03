"""Performance metrics, including Omega and the Deflated Sharpe Ratio.

Deflated / Probabilistic Sharpe follow Bailey & Lopez de Prado (2014),
"The Deflated Sharpe Ratio: Correcting for Selection Bias, Backtest Overfitting and Non-Normality".
All Sharpe inputs to PSR/DSR are per-period (not annualized).
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy import stats

EULER = 0.5772156649015329


def sharpe(r, periods: int = 252) -> float:
    r = np.asarray(r, float)
    return float(r.mean() / r.std(ddof=1) * np.sqrt(periods)) if r.std(ddof=1) > 0 else 0.0


def sortino(r, periods: int = 252) -> float:
    r = np.asarray(r, float)
    dn = np.sqrt(np.mean(np.minimum(r, 0) ** 2))
    return float(r.mean() / dn * np.sqrt(periods)) if dn > 0 else np.inf


def omega(r, threshold: float = 0.0) -> float:
    """Sum of gains above threshold / sum of losses below it. >1 = more gain than pain."""
    r = np.asarray(r, float) - threshold
    loss = -r[r < 0].sum()
    return float(r[r > 0].sum() / loss) if loss > 0 else np.inf


def max_drawdown(r) -> float:
    eq = np.cumprod(1 + np.asarray(r, float))
    return float((eq / np.maximum.accumulate(eq) - 1).min())


def cvar(r, q: float = 0.05) -> float:
    r = np.asarray(r, float)
    cut = np.quantile(r, q)
    return float(r[r <= cut].mean())


def probabilistic_sharpe(sr: float, T: int, skew: float, kurt: float, sr_bench: float = 0.0) -> float:
    """P(true SR > sr_bench). sr per period, kurt = raw (normal = 3)."""
    den = np.sqrt(max(1 - skew * sr + (kurt - 1) / 4 * sr ** 2, 1e-12))
    return float(stats.norm.cdf((sr - sr_bench) * np.sqrt(T - 1) / den))


def expected_max_sharpe(n_trials: int, sr_var: float) -> float:
    """Expected best per-period Sharpe among n_trials skill-less strategies."""
    if n_trials <= 1:
        return 0.0
    z = stats.norm.ppf
    return float(np.sqrt(sr_var) * ((1 - EULER) * z(1 - 1 / n_trials) + EULER * z(1 - 1 / (n_trials * np.e))))


def deflated_sharpe(r, n_trials: int, sr_var: float) -> float:
    """Probability the strategy's Sharpe beats the best you'd expect from n_trials of pure luck."""
    r = np.asarray(r, float)
    sr = r.mean() / r.std(ddof=1)
    return probabilistic_sharpe(sr, len(r), stats.skew(r), stats.kurtosis(r, fisher=False),
                                expected_max_sharpe(n_trials, sr_var))


def trades_to_daily(trades: pd.DataFrame, risk: float = 0.005) -> pd.Series:
    """Trade R-multiples -> daily account returns at a fixed risk per trade (P&L booked on entry day)."""
    d = pd.to_datetime(trades["t"]).dt.tz_convert(None).dt.normalize()
    s = (trades["R"] * risk).groupby(d.values).sum()
    return s.reindex(pd.bdate_range(s.index.min(), s.index.max()), fill_value=0.0)


def summary(daily: pd.Series) -> dict:
    r = daily.values
    yrs = len(r) / 252
    return {
        "cagr": float(np.prod(1 + r) ** (1 / yrs) - 1) if yrs > 0 else 0.0,
        "sharpe": sharpe(r), "sortino": sortino(r), "omega": omega(r),
        "max_dd": max_drawdown(r), "cvar95_daily": cvar(r),
        "skew": float(stats.skew(r)), "excess_kurtosis": float(stats.kurtosis(r)),
    }
