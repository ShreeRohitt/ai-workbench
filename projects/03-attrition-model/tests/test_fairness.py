"""Spec tests for fairness.py. (Tests: Claude. group_rates: Rohit.)"""

import numpy as np
import pandas as pd
import pytest

from attrition.cv import cross_validate
from attrition.fairness import group_rates, oof_flags
from attrition.features import age_band
from attrition.load import TARGET

# ---------- group_rates (Rohit) ----------


def toy():
    # index deliberately not 0..n-1
    idx = [10, 11, 12, 13, 14, 15, 16, 17, 18, 19]
    flagged = pd.Series([1, 1, 0, 0, 0, 1, 0, 0, 0, 0], index=idx)
    left = pd.Series([1, 0, 1, 0, 0, 1, 1, 0, 0, 0], index=idx)
    group = pd.Series(["A", "A", "A", "A", "A", "B", "B", "B", "B", "B"], index=idx)
    return flagged, left, group


def test_hand_computed_counts_and_rates():
    # A: 5 people, 2 left (10, 12), 2 flagged (10, 11), 1 flagged leaver (10)
    # B: 5 people, 2 left (15, 16), 1 flagged (15), 1 flagged leaver (15)
    out = group_rates(*toy())
    assert list(out.index) == ["A", "B"]
    assert out.loc["A", ["n", "n_leavers", "n_flagged"]].tolist() == [5, 2, 2]
    assert out.loc["B", ["n", "n_leavers", "n_flagged"]].tolist() == [5, 2, 1]
    assert out.loc["A", "flag_rate"] == pytest.approx(2 / 5)
    assert out.loc["A", "precision"] == pytest.approx(1 / 2)
    assert out.loc["A", "recall"] == pytest.approx(1 / 2)
    assert out.loc["B", "flag_rate"] == pytest.approx(1 / 5)
    assert out.loc["B", "precision"] == pytest.approx(1.0)
    assert out.loc["B", "recall"] == pytest.approx(1 / 2)


def test_standard_errors():
    out = group_rates(*toy())
    assert out.loc["A", "flag_rate_se"] == pytest.approx(np.sqrt(0.4 * 0.6 / 5))
    assert out.loc["A", "precision_se"] == pytest.approx(np.sqrt(0.5 * 0.5 / 2))
    assert out.loc["A", "recall_se"] == pytest.approx(np.sqrt(0.5 * 0.5 / 2))
    assert out.loc["B", "precision_se"] == pytest.approx(0.0)  # p = 1 -> no spread


def test_group_with_nobody_flagged_gives_nan_precision():
    flagged, left, group = toy()
    flagged.loc[15] = 0  # B now has nobody on the list
    out = group_rates(flagged, left, group)
    assert out.loc["B", "n_flagged"] == 0
    assert out.loc["B", "flag_rate"] == pytest.approx(0.0)
    assert np.isnan(out.loc["B", "precision"]) and np.isnan(out.loc["B", "precision_se"])
    assert out.loc["B", "recall"] == pytest.approx(0.0)


def test_group_with_no_leavers_gives_nan_recall():
    flagged, left, group = toy()
    left.loc[[15, 16]] = 0  # B now has no leavers
    out = group_rates(flagged, left, group)
    assert np.isnan(out.loc["B", "recall"]) and np.isnan(out.loc["B", "recall_se"])


def test_counts_add_up_to_the_whole_list():
    flagged, left, group = toy()
    out = group_rates(flagged, left, group)
    assert out["n"].sum() == len(group)
    assert out["n_flagged"].sum() == flagged.sum()
    assert out["n_leavers"].sum() == left.sum()


def test_mismatched_index_raises():
    flagged, left, group = toy()
    with pytest.raises(ValueError):
        group_rates(flagged, left, group.set_axis(range(10)))


def test_non_binary_values_raise():
    flagged, left, group = toy()
    with pytest.raises(ValueError):
        group_rates(flagged.replace(1, 2), left, group)
    with pytest.raises(ValueError):
        group_rates(flagged, left.astype(float) * 0.5, group)


# ---------- oof_flags (Claude) ----------


@pytest.fixture
def train():
    rng = np.random.default_rng(0)
    y = np.array([1] * 80 + [0] * 420)
    rng.shuffle(y)
    return pd.DataFrame({"noise": rng.random(500), TARGET: y}, index=np.arange(2000, 2500))


def noisy(fit_df, eval_df):
    return eval_df["noise"].to_numpy()


def test_oof_every_person_once_per_repeat(train):
    flags = oof_flags(train, noisy, n_repeats=3)
    assert len(flags) == 3 * len(train)
    assert (flags.groupby("repeat").apply(lambda d: d.index.is_unique)).all()
    assert set(flags.index) == set(train.index)


def test_oof_flags_k_per_fold_and_matches_cross_validate(train):
    flags = oof_flags(train, noisy)
    per_fold = flags.groupby(["repeat", "fold"])
    assert (per_fold["flagged"].sum() == 10).all()  # 100 eval rows per fold, 10%
    precision = per_fold.apply(lambda d: d.loc[d.flagged == 1, "left"].mean()).to_numpy()
    np.testing.assert_allclose(precision, cross_validate(train, noisy)["precision_at_k"])


# ---------- age_band (Claude) ----------


def test_age_band_edges():
    ages = pd.Series([18, 29, 30, 39, 40, 49, 50, 60])
    assert age_band(ages).tolist() == [
        "under 30",
        "under 30",
        "30-39",
        "30-39",
        "40-49",
        "40-49",
        "50+",
        "50+",
    ]
