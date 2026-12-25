"""Small, well-known statistical primitives (plan section 4.5).

FaultLine does not implement custom significance tests; anything beyond these standard formulas
comes from mature libraries or policy-diff.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

Z_95 = 1.959963984540054


@dataclass(frozen=True)
class Interval:
    low: float
    high: float


def wilson_interval(successes: int, trials: int, z: float = Z_95) -> Interval:
    """Wilson score interval for a binomial proportion (well behaved at small ``trials``)."""
    if trials <= 0:
        return Interval(0.0, 1.0)
    if not 0 <= successes <= trials:
        raise ValueError("successes must be between 0 and trials")
    p = successes / trials
    denominator = 1 + z * z / trials
    centre = (p + z * z / (2 * trials)) / denominator
    margin = z * math.sqrt(p * (1 - p) / trials + z * z / (4 * trials * trials)) / denominator
    return Interval(max(0.0, centre - margin), min(1.0, centre + margin))


def binomial_tail(hits: int, trials: int, rate: float) -> float:
    """Exact probability of at least ``hits`` successes in ``trials`` at success rate ``rate``."""
    if not 0 <= hits <= trials:
        raise ValueError("hits must be between 0 and trials")
    if not 0.0 <= rate <= 1.0:
        raise ValueError("rate must be between 0 and 1")
    if hits == 0:
        return 1.0
    total = math.fsum(
        math.comb(trials, k) * rate**k * (1 - rate) ** (trials - k) for k in range(hits, trials + 1)
    )
    return min(1.0, total)


def benjamini_hochberg(p_values: Sequence[float], q: float) -> list[bool]:
    """Which hypotheses to reject while keeping the false discovery rate at ``q``."""
    count = len(p_values)
    order = sorted(range(count), key=lambda i: p_values[i])
    passed = 0
    for rank, i in enumerate(order, start=1):
        if p_values[i] <= q * rank / count:
            passed = rank
    chosen = set(order[:passed])
    return [i in chosen for i in range(count)]


def mcnemar_exact(fixed: int, broken: int) -> float:
    """One-sided exact McNemar test that ``fixed`` pairs outnumber ``broken`` ones by chance."""
    if fixed < 0 or broken < 0:
        raise ValueError("pair counts must not be negative")
    trials = fixed + broken
    return 1.0 if trials == 0 else binomial_tail(fixed, trials, 0.5)


def holm(p_values: Sequence[float]) -> list[float]:
    """Holm-adjusted p-values, in the given order."""
    order = sorted(range(len(p_values)), key=lambda i: p_values[i])
    adjusted = [0.0] * len(p_values)
    largest = 0.0
    for rank, index in enumerate(order):
        largest = max(largest, min(1.0, (len(p_values) - rank) * p_values[index]))
        adjusted[index] = largest
    return adjusted


def paired_change(fixed: int, broken: int, pairs: int, z: float = Z_95) -> Interval:
    """Interval for the change of a failure rate between paired runs (Agresti and Min, 2005)."""
    if pairs < 1 or fixed < 0 or broken < 0 or fixed + broken > pairs:
        raise ValueError("invalid pair counts")
    n = pairs + 2
    b, c = fixed + 0.5, broken + 0.5
    center = (c - b) / n
    spread = z * math.sqrt(max(0.0, (b + c) - (c - b) ** 2 / n)) / n
    return Interval(max(-1.0, center - spread), min(1.0, center + spread))
