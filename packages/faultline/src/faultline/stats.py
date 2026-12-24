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
