import numpy as np
import pandas as pd
import pytest

from validation.splits import PurgedKFold, WalkForwardSplit
from validation.synthetic import timestamps

T, END = timestamps(days=30, minutes=60, horizon=10)


def test_walk_forward_never_trains_on_the_future():
    for train, test in WalkForwardSplit(5).split(T, END):
        assert train.max() < test.min()
        assert (END.iloc[train] <= T.iloc[test[0]]).all()


def test_walk_forward_tests_every_block_after_the_first_once():
    tested = np.concatenate([te for _, te in WalkForwardSplit(5).split(T, END)])
    assert len(tested) == len(np.unique(tested))
    assert tested.max() == len(T) - 1
    assert T.iloc[tested].dt.date.nunique() == 24


def test_walk_forward_training_window_expands():
    sizes = [len(tr) for tr, _ in WalkForwardSplit(5).split(T, END)]
    assert sizes == sorted(sizes) and len(sizes) == 4


def test_walk_forward_purges_labels_that_cross_a_boundary():
    # Labels lasting 3 days must cost the training set its last 3 days.
    end = T + pd.Timedelta(days=3)
    for train, test in WalkForwardSplit(5).split(T, end):
        assert (end.iloc[train] <= T.iloc[test[0]]).all()
        assert len(train) < test[0]


def test_blocks_never_split_a_day():
    for splitter in (WalkForwardSplit(7), PurgedKFold(7)):
        for _, test in splitter.split(T, END):
            days = T.iloc[test].dt.date
            assert (days.value_counts() == 60).all()


def test_purged_kfold_has_no_label_overlap_but_does_use_the_future():
    end = T + pd.Timedelta(days=2)
    used_future = False
    for train, test in PurgedKFold(5, embargo_frac=0.0).split(T, end):
        lo, hi = T.iloc[test[0]], end.iloc[test].max()
        assert not ((T.iloc[train] < hi) & (end.iloc[train] > lo)).any()
        used_future |= train.max() > test.max()
    assert used_future


def test_embargo_removes_rows_after_the_test_block():
    _, test = next(iter(PurgedKFold(5, 0.05).split(T, END)))
    train, _ = next(iter(PurgedKFold(5, 0.05).split(T, END)))
    assert train.min() >= test.max() + 1 + 0.05 * len(T)


@pytest.mark.parametrize("bad", [T.iloc[::-1], T.iloc[:-1]])
def test_bad_input_is_rejected(bad):
    with pytest.raises(ValueError):
        list(WalkForwardSplit(5).split(bad, END))
