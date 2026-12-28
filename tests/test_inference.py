import numpy as np
import pytest

from validation import inference as inf
from validation.synthetic import forward_return, simulate


def test_pvalue_is_never_zero():
    assert inf.mc_pvalue(np.zeros(99), 5.0) == pytest.approx(0.01)
    assert inf.mc_pvalue(np.ones(99), 0.5) == 1.0


def test_day_swap_statistic_matches_direct_calculation():
    s = simulate(np.random.default_rng(0), days=20, minutes=30)
    obs, _ = inf.day_swap_test(s.signal, s.ret, 9, np.random.default_rng(1))
    direct = np.mean((s.signal - s.signal.mean()) * (s.ret - s.ret.mean()))
    assert obs == pytest.approx(direct)


def test_day_swap_finds_a_large_planted_edge():
    s = simulate(np.random.default_rng(0), edge_bps=0.3)
    _, p = inf.day_swap_test(s.signal[:, :-9], forward_return(s.ret, 10), 199, np.random.default_rng(1))
    assert p < 0.05


def test_day_swap_false_positive_rate_is_near_nominal():
    rng = np.random.default_rng(3)
    ps = []
    for _ in range(300):
        s = simulate(rng, days=60, minutes=40)
        ps.append(inf.day_swap_test(s.signal[:, :-9], forward_return(s.ret, 10), 99, rng)[1])
    assert 0.02 < np.mean(np.array(ps) <= 0.05) < 0.09


def test_search_correction_is_never_more_generous():
    rng = np.random.default_rng(4)
    for _ in range(20):
        out = inf.best_of_n_test(rng.standard_normal((15, 250)), 199, rng)
        assert out["p_corrected"] >= out["p_uncorrected"]


def test_best_of_n_sharpe_matches_plain_sharpe():
    x = np.random.default_rng(5).standard_normal((4, 250))
    out = inf.best_of_n_test(x, 9, np.random.default_rng(0))
    assert out["sharpe"] == pytest.approx(max(inf.sharpe(v) for v in x))


def test_idle_days_lower_sharpe():
    active = np.random.default_rng(6).normal(0.001, 0.005, 25)
    assert abs(inf.sharpe(np.r_[active, np.zeros(225)])) < abs(inf.sharpe(active))


def test_bootstrap_interval_contains_the_mean():
    mean, lo, hi = inf.day_bootstrap_ci(np.random.default_rng(7).normal(1, 1, 200), rng=np.random.default_rng(8))
    assert lo < mean < hi
