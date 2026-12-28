import numpy as np
import pytest

from validation.synthetic import ar1, forward_return, simulate, timestamps


def test_forward_return_uses_only_the_window_it_claims():
    r = np.arange(12, dtype=float).reshape(2, 6)
    f = forward_return(r, 3)
    assert f.shape == (2, 4)
    assert f[0, 0] == 0 + 1 + 2 and f[1, 3] == 9 + 10 + 11


def test_ar1_is_stationary_with_the_requested_persistence():
    x = ar1(np.random.default_rng(0), 4000, 60, 0.9)
    assert x[:, 0].std() == pytest.approx(1, abs=0.05)
    assert x[:, -1].std() == pytest.approx(1, abs=0.05)
    assert np.corrcoef(x[:, 30], x[:, 31])[0, 1] == pytest.approx(0.9, abs=0.02)


def test_planted_edge_has_the_stated_size():
    s = simulate(np.random.default_rng(1), days=5000, minutes=60, edge_bps=1.0)
    slope = (s.signal * s.ret).mean() / (s.signal**2).mean()
    assert slope * 1e4 == pytest.approx(1.0, abs=0.05)


def test_timestamps_line_up_with_flattened_arrays():
    t, end = timestamps(3, 5, 10)
    assert len(t) == 15 and t.is_monotonic_increasing
    assert ((end - t).dt.total_seconds() == 600).all()
