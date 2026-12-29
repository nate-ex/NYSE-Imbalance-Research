import numpy as np
import pandas as pd
import pytest

from imbalance.features import HORIZON, build, latest_by_symbol
from imbalance.feed import MINUTES, NULL, World, simulate
from imbalance.study import FAMILY, Holdout, holm, run, test, trade_value

MESSAGES, BARS = simulate(NULL, days=6, symbols=8, seed=3)
DAYS = pd.DatetimeIndex(BARS["time"].dt.normalize().unique())


def msg(rows):
    return pd.DataFrame(rows, columns=["time", "symbol", "side", "shares", "last_price", "adv_shares"]).assign(
        time=lambda d: pd.to_datetime(d["time"]))


def test_latest_message_per_symbol_is_used_and_resets_each_day():
    days = pd.DatetimeIndex(["2024-01-02", "2024-01-03"])
    m = msg([("2024-01-02 14:00:10", 0, 1, 100, 10.0, 1000), ("2024-01-02 14:00:50", 0, -1, 50, 10.0, 1000),
             ("2024-01-02 14:03:00", 1, 1, 10, 20.0, 1000), ("2024-01-03 14:05:00", 0, 1, 5, 10.0, 1000)])
    dollars, of_adv = latest_by_symbol(m, days)
    assert dollars[0, 0, 0] == -500 and dollars[0, 60, 0] == -500  # last message in the minute wins, then holds
    assert np.isnan(dollars[0, 2, 1]) and dollars[0, 3, 1] == 200
    assert np.isnan(dollars[1, 4, 0]) and dollars[1, 5, 0] == 50  # nothing carries over from the day before
    assert of_adv[0, 0, 0] == pytest.approx(-0.05)


def test_features_ignore_everything_that_has_not_happened_yet():
    full = build(MESSAGES, BARS)
    cut = 70  # keep messages only through minute 70 of every day
    minute = (MESSAGES["time"] - MESSAGES["time"].dt.normalize() - pd.Timedelta(hours=14)) // pd.Timedelta(minutes=1)
    later = BARS.copy()
    later.loc[np.tile(np.arange(MINUTES) > cut, len(DAYS)), "close"] = 1.0
    part = build(MESSAGES[minute <= cut], later)
    for name in set(full) - {"fwd", "abs_fwd"}:
        np.testing.assert_allclose(part[name][:, : cut + 1], full[name][:, : cut + 1], err_msg=name)


def test_forward_return_matches_prices_and_stays_inside_the_day():
    f, close = build(MESSAGES, BARS), BARS["close"].to_numpy().reshape(len(DAYS), MINUTES)
    assert f["fwd"][2, 40] == pytest.approx(close[2, 40 + HORIZON] / close[2, 40] - 1)
    assert np.isnan(f["fwd"][:, -HORIZON:]).all()


def test_bad_messages_are_rejected():
    with pytest.raises(ValueError):
        latest_by_symbol(MESSAGES.assign(side=0), DAYS)
    with pytest.raises(ValueError):
        latest_by_symbol(MESSAGES.assign(time=MESSAGES["time"] + pd.Timedelta(hours=5)), DAYS)


def test_holm_matches_a_worked_example():
    adjusted, reject = holm(np.array([0.01, 0.04, 0.03, 0.005]))
    np.testing.assert_allclose(adjusted, [0.03, 0.06, 0.06, 0.02])
    assert list(reject) == [True, False, False, True]


def test_holdout_opens_once_and_does_not_overlap_development():
    data = {"fwd": np.arange(20.0).reshape(10, 2)}
    h = Holdout(data)
    assert h.development()["fwd"].max() < h.open_once()["fwd"].min()
    with pytest.raises(RuntimeError):
        h.open_once()


def test_controls_remove_an_effect_that_only_works_through_them():
    rng = np.random.default_rng(0)
    level = rng.standard_normal((200, MINUTES))
    data = {"level": level, "breadth": level + rng.standard_normal(level.shape),
            "fwd": 1e-4 * level + 1e-3 * rng.standard_normal(level.shape)}
    by_id = {h.id: h for h in FAMILY}
    assert test(by_id["D1"], data, rng, 199, 50)["p"] < 0.02
    assert abs(test(by_id["D5"], data, rng, 199, 50)["effect_bps"]) < 0.25


def test_strong_planted_effects_are_confirmed():
    strong = World("strong", drift_bps=1.0, vol_gain=0.8)
    table = run(build(*simulate(strong, days=200, symbols=15, seed=1)), n_perm=499).set_index("id")
    assert table.loc["D4", "verdict"].startswith("confirmed") and table.loc["S1", "verdict"] == "confirmed, size only"


def test_trades_do_not_overlap_and_follow_the_feature():
    f = build(MESSAGES, BARS)
    f["fwd"] = np.abs(np.nan_to_num(f["fwd"])) * np.sign(f["level"]) + 1e-9 * np.sign(f["level"])
    out = trade_value(FAMILY[0], f, threshold=0.0)
    assert out["hit_rate"] == 1.0 and out["trades"] <= len(DAYS) * MINUTES / HORIZON


test.__test__ = False  # imported function, not a test
