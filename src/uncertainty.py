"""Paired confidence intervals for changes in sentence-level accuracy."""
import numpy as np


def paired_ci(differences, seed=2026):
    """Return the 2.5th and 97.5th percentiles of 10,000 paired bootstrap means.

    Each entry is the difference between methods for one sentence. Counting
    copies of each distinct difference in a resample is equivalent to drawing
    sentence indices with replacement and uses less memory.
    """
    d = np.asarray(differences, dtype=float)
    values, counts = np.unique(d, return_counts=True)
    rng = np.random.default_rng(seed)
    draws = rng.multinomial(len(d), counts / len(d), size=10_000)
    means = draws @ values / len(d)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return [float(lo), float(hi)]
