import numpy as np
from qf import metrics as M


def test_omega_simple():
    assert M.omega([0.02, -0.01, 0.01, -0.01]) == 1.5


def test_max_drawdown():
    assert abs(M.max_drawdown([0.1, -0.5, 0.2]) - (-0.5)) < 1e-12


def test_sharpe_zero_mean():
    r = np.array([0.01, -0.01] * 50)
    assert abs(M.sharpe(r)) < 1e-9


def test_dsr_penalizes_more_trials():
    rng = np.random.default_rng(0)
    r = rng.normal(0.0005, 0.01, 2000)
    few = M.deflated_sharpe(r, n_trials=2, sr_var=0.0005)
    many = M.deflated_sharpe(r, n_trials=500, sr_var=0.0005)
    assert many < few


def test_psr_bounds():
    p = M.probabilistic_sharpe(0.05, 1000, 0.0, 3.0)
    assert 0.5 < p < 1.0
