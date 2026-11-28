"""Fairness checks on out-of-fold predictions: does the top-10% list treat groups differently?

`oof_flags`, `fairness_table`, plots: Claude (wiring). `group_rates`: written by Claude at
Rohit's request (2026-11-28), walked through in session.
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
    """
    if not (flagged.index.equals(left.index) and flagged.index.equals(group.index)):
        raise ValueError("flagged, left and group must share the same index")
    for name, values in (("flagged", flagged), ("left", left)):
        if not set(pd.unique(values)).issubset({0, 1}):
            raise ValueError(f"{name} must contain only 0 and 1")

    people = pd.DataFrame({"flagged": flagged, "left": left, "group": group})
    people["hit"] = people["flagged"] * people["left"]  # on the list AND actually left
    counts = people.groupby("group").agg(
        n=("flagged", "size"),
        n_leavers=("left", "sum"),
        n_flagged=("flagged", "sum"),
        hits=("hit", "sum"),
    )

    out = counts[["n", "n_leavers", "n_flagged"]].copy()
    for rate, numerator, denominator in [
        ("flag_rate", "n_flagged", "n"),
        ("precision", "hits", "n_flagged"),
        ("recall", "hits", "n_leavers"),
    ]:
        den = counts[denominator].where(counts[denominator] > 0)  # 0 -> NaN, so p is NaN
        p = counts[numerator] / den
        out[rate] = p
        out[f"{rate}_se"] = np.sqrt(p * (1 - p) / den)
    out.index.name = None
    return out.sort_index()


def fairness_table(flags: pd.DataFrame, group: pd.Series) -> pd.DataFrame:
    """`group_rates` on each CV repeat (everyone once), averaged over repeats.

    Counts and standard errors are per repeat, i.e. based on the real number of people, not
    5x that. `*_repeat_sd` is the spread of each rate across repeats (fold-split noise only).
    """
    per_repeat = [
        group_rates(d["flagged"], d["left"], group.loc[d.index]) for _, d in flags.groupby("repeat")
    ]
    stacked = pd.concat(per_repeat)
    table = stacked.groupby(level=0).mean()
    for rate in ("flag_rate", "precision", "recall"):
        table[f"{rate}_repeat_sd"] = stacked[rate].groupby(level=0).std()
    return table


ATTRIBUTES = ["Gender", "Age band", "MaritalStatus"]
RATES = {"flag_rate": "Flag rate", "precision": "Precision", "recall": "Recall"}


def plot_fairness(tables: dict[str, pd.DataFrame], overall: dict[str, float], path) -> None:
    """Rows = attribute, columns = rate. Dot = group's rate, bar = 95% interval (±1.96 SE),
    vertical line = whole-population value. (Boilerplate: Claude.)"""
    import matplotlib.pyplot as plt

    from attrition.plots import BAR, INK, INK_2, RULE

    heights = [len(t) for t in tables.values()]
    fig, axes = plt.subplots(
        len(tables),
        len(RATES),
        figsize=(11, 0.55 * sum(heights) + 2),
        sharex="col",
        gridspec_kw={"height_ratios": heights},
    )
    for r, (attr, table) in enumerate(tables.items()):
        labels = [f"{g}  (n={int(n)})" for g, n in zip(table.index, table["n"], strict=True)]
        for c, (rate, title) in enumerate(RATES.items()):
            ax = axes[r, c]
            y = np.arange(len(table))
            ax.errorbar(
                table[rate],
                y,
                xerr=1.96 * table[f"{rate}_se"],
                fmt="o",
                color=BAR,
                ecolor=BAR,
                elinewidth=2,
                markersize=6,
                capsize=0,
            )
            ax.axvline(overall[rate], color=INK_2, lw=1, ls="--", zorder=0)
            ax.set_yticks(y, labels if c == 0 else [""] * len(y))
            ax.set_ylim(len(table) - 0.5, -0.5)
            ax.set_xlim(0, 1)
            ax.grid(axis="x", color=RULE, lw=0.5)
            ax.tick_params(colors=INK_2, length=0)
            for side in ("top", "right", "left"):
                ax.spines[side].set_visible(False)
            ax.spines["bottom"].set_color(RULE)
            if r == 0:
                ax.set_title(title, loc="left", fontsize=11, color=INK)
            if c == 0:
                ax.set_ylabel(attr, color=INK, fontsize=10)
    fig.text(
        0.01,
        0.005,
        "Plain LR, out-of-fold top 10%, averaged over 5 CV repeats. "
        "Bar = 95% interval; dashed line = everyone.",
        fontsize=8,
        color=INK_2,
    )
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    from pathlib import Path

    from attrition.baselines import logistic_model
    from attrition.features import CATEGORICAL, NUMERIC, age_band
    from attrition.load import load_raw
    from attrition.split import make_split

    train, _ = make_split(load_raw())
    flags = oof_flags(train, logistic_model(NUMERIC, CATEGORICAL))
    groups = {
        "Gender": train["Gender"],
        "Age band": age_band(train["Age"]).replace({"under 30": "<30"}),
        "MaritalStatus": train["MaritalStatus"],
    }
    order = {"Age band": ["<30", "30-39", "40-49", "50+"]}
    everyone = fairness_table(flags, pd.Series("all", index=train.index)).iloc[0]
    overall = {rate: everyone[rate] for rate in RATES}

    tables = {}
    pd.set_option("display.width", 140)
    print(
        f"Plain LR, out-of-fold top 10%, 5 repeats. Everyone: n {int(everyone.n)}, "
        + ", ".join(f"{r} {overall[r]:.3f}" for r in RATES)
    )
    for attr, group in groups.items():
        table = fairness_table(flags, group)
        if attr in order:
            table = table.loc[order[attr]]
        table.insert(2, "leave_rate", table["n_leavers"] / table["n"])
        tables[attr] = table
        cols = ["n", "leave_rate", "n_flagged"] + [c for r in RATES for c in (r, f"{r}_se")]
        print(f"\n{attr}\n{table[cols].round(3).to_string()}")

    path = Path(__file__).resolve().parents[1] / "docs" / "figures" / "fairness.png"
    plot_fairness(tables, overall, path)
    print(f"\nplot: {path}")


if __name__ == "__main__":
    main()
