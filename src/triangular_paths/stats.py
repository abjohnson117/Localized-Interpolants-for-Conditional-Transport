"""Seed statistics: every curve point is a geometric mean over seeds with a 95% t-interval."""

import numpy as np
from scipy import stats


def gm_ci(values):
    """(geometric mean, lower, upper): 95% t-interval of the mean log value."""
    lv = np.log(np.asarray(values, np.float64))
    h = stats.t.ppf(0.975, len(lv) - 1) * lv.std(ddof=1) / np.sqrt(len(lv))
    m = lv.mean()
    return np.exp(m), np.exp(m - h), np.exp(m + h)


def summarize(df, x, metrics, schedules, seeds):
    """One row per (metric, x value) with {schedule}_gm / _lo / _hi columns.
    df: seed-level table with columns schedule, seed, x and the metrics."""
    rows = []
    for m in metrics:
        for xv in sorted(df[x].unique()):
            row = {"metric": m, x: xv}
            for s in schedules:
                sub = df[(df.schedule == s) & (df[x] == xv)].sort_values("seed")
                assert list(sub.seed) == list(seeds), (m, s, xv, list(sub.seed))
                row.update(dict(zip((f"{s}_gm", f"{s}_lo", f"{s}_hi"), gm_ci(sub[m]))))
            rows.append(row)
    return rows
