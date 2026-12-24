"""The validation decision, free of any rollout (ADR 0012)."""

from __future__ import annotations

from collections.abc import Sequence

from faultline.schema import ValidationRule, ValidationVerdict
from faultline.stats import binomial_tail, wilson_interval


def threshold(rule: ValidationRule, failures: int, episodes: int) -> float:
    """The rate a failure must exceed: the clean rate plus a margin, or its upper bound."""
    upper = wilson_interval(failures, episodes).high
    return min(1.0, max(failures / episodes + rule.margin, upper))


def decide(
    rule: ValidationRule, limit: float, hits: int, attempts: int
) -> ValidationVerdict | None:
    """The verdict at one look, or ``None`` to go on."""
    level = rule.alpha / len(rule.looks)
    if binomial_tail(hits, attempts, limit) <= level:
        return ValidationVerdict.VALIDATED
    # At most ``hits`` hits is at least ``attempts - hits`` misses.
    if binomial_tail(attempts - hits, attempts, 1.0 - limit) <= level:
        return ValidationVerdict.REJECTED
    return ValidationVerdict.FLAKY if attempts >= rule.looks[-1] else None


def sequential_p_value(rule: ValidationRule, limit: float, reproduced: Sequence[bool]) -> float:
    """Smallest p-value over the looks taken, corrected for the number of planned looks."""
    taken = [n for n in rule.looks if n <= len(reproduced)]
    best = min((binomial_tail(sum(reproduced[:n]), n, limit) for n in taken), default=1.0)
    return min(1.0, len(rule.looks) * best)


def false_verdict_rates(rule: ValidationRule, limit: float, rate: float) -> tuple[float, float]:
    """Exact probability of ``validated`` and of ``rejected`` when the true rate is ``rate``."""
    running = {0: 1.0}
    validated = rejected = 0.0
    attempts = 0
    for look in rule.looks:
        for _ in range(look - attempts):
            after: dict[int, float] = {}
            for hits, probability in running.items():
                after[hits] = after.get(hits, 0.0) + probability * (1 - rate)
                after[hits + 1] = after.get(hits + 1, 0.0) + probability * rate
            running = after
        attempts = look
        undecided: dict[int, float] = {}
        for hits, probability in running.items():
            verdict = decide(rule, limit, hits, attempts)
            if verdict is ValidationVerdict.VALIDATED:
                validated += probability
            elif verdict is ValidationVerdict.REJECTED:
                rejected += probability
            else:
                undecided[hits] = probability
        running = undecided
    return validated, rejected
