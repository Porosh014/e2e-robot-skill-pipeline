"""Turning evaluation episodes into numbers you can compare.

    wilson_interval(k, n)    95% confidence interval for a success rate of k out of n episodes

Why an interval: 50 episodes is a small sample. 40/50 = 80% really means "somewhere around 67-89%",
so two checkpoints whose intervals overlap heavily have not been shown to differ. The Wilson interval
stays sensible near 0% and 100%, where the simple p ± 1.96·sqrt(p(1-p)/n) breaks down.
"""

from __future__ import annotations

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
