"""Turning evaluation episodes into numbers you can compare.

    wilson_interval(k, n)    95% confidence interval for a success rate of k out of n episodes
    mcnemar_exact_p(b, c)    are two policies different, judged on the same layouts?

Why an interval: 50 episodes is a small sample. 40/50 = 80% really means "somewhere around 67-89%",
so two checkpoints whose intervals overlap heavily have not been shown to differ. The Wilson interval
stays sensible near 0% and 100%, where the simple p ± 1.96·sqrt(p(1-p)/n) breaks down.
"""

from __future__ import annotations

import math

import numpy as np


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% range for the true success rate after `successes` out of `n` episodes."""
    if n == 0:
        return 0.0, 0.0
    p = successes / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return centre - half, centre + half


def mcnemar_exact_p(only_a: int, only_b: int) -> float:
    """Exact two-sided McNemar test for two policies run on the SAME layouts and seeds.

    Layouts both solve (or both fail) say nothing about which is better; only the disagreements count.
    only_a = layouts only policy A solved, only_b = layouts only B solved. If A and B were equally good,
    each disagreement would be a coin flip, so the p-value is the chance of a split at least this
    lopsided out of only_a + only_b fair flips. Small p (< 0.05): the difference is unlikely to be luck.
    """
    n = only_a + only_b
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(only_a, only_b) + 1)) / 2**n
    return min(1.0, 2 * tail)
