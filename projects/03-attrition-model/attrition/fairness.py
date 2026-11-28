"""Fairness checks on out-of-fold predictions: does the top-10% list treat groups differently?

`oof_flags`: Claude (wiring, same folds as cross_validate). `group_rates`: Rohit (core logic).
Groups (Gender, age band, MaritalStatus) are never model inputs; they are only used here.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold

from attrition.cv import ScoreFn
from attrition.load import TARGET


def oof_flags(
    train: pd.DataFrame,
    make_scores: ScoreFn,
    k_frac: float = 0.10,
    n_splits: int = 5,
    n_repeats: int = 5,
    seed: int = 42,
) -> pd.DataFrame:
    """Out-of-fold top-k flags: who would HR call, scored by a model that never saw them?

    Same folds as `cross_validate` (same seed). In each fold the top k = round(k_frac * n) eval
    rows by score are flagged; ties keep row order, like `precision_at_k`.

    Returns one row per (repeat, person): index = train's index, columns
      repeat, fold, score, flagged (0/1), left (0/1).
    Every person appears exactly once per repeat.
    """
    y = train[TARGET].to_numpy()
    cv = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)
    parts = []
    for i, (fit_idx, eval_idx) in enumerate(cv.split(np.zeros(len(train)), y)):
        repeat, fold = divmod(i, n_splits)
        fit_df, eval_df = train.iloc[fit_idx].copy(), train.iloc[eval_idx].copy()
        scores = np.asarray(make_scores(fit_df, eval_df.drop(columns=[TARGET])), dtype=float)
        k = max(1, int(round(k_frac * len(eval_df))))
        flagged = np.zeros(len(eval_df), dtype=int)
        flagged[np.argsort(-scores, kind="stable")[:k]] = 1
        parts.append(
            pd.DataFrame(
                {
                    "repeat": repeat,
                    "fold": fold,
                    "score": scores,
                    "flagged": flagged,
                    "left": eval_df[TARGET].to_numpy(),
                },
                index=eval_df.index,
            )
        )
    return pd.concat(parts)


def group_rates(flagged: pd.Series, left: pd.Series, group: pd.Series) -> pd.DataFrame:
    """Per group: how often the list picks them, and how right it is about them.

    flagged: 1 if the person is in HR's top-k list, else 0
    left:    1 if the person actually left, else 0
    group:   the person's group label (e.g. "Female"); all three share the same index

    Returns one row per group (index = group label, sorted), columns:
      n            people in the group
      n_leavers    of them, how many left
      n_flagged    of them, how many are on the list
      flag_rate    n_flagged / n                       (share of the group that gets a call)
      precision    flagged leavers / n_flagged         (of the group's calls, share that hit)
      recall       flagged leavers / n_leavers         (of the group's leavers, share reached)
      flag_rate_se, precision_se, recall_se
                   standard error of each rate: sqrt(p * (1 - p) / its denominator)

    A rate whose denominator is 0 (e.g. nobody in the group flagged) is NaN, not an error;
    so is its standard error.
    Raises ValueError if the three indexes differ, or flagged/left hold anything but 0 and 1.

    Core logic: Rohit.
    """
    raise NotImplementedError("Rohit: Step 2 of 03-M5")
