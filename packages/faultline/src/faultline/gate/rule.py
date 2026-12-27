"""The gate's decisions, free of any rollout (ADRs 0016 and 0017)."""

from __future__ import annotations

from collections.abc import Sequence

from faultline.schema import GateRule, GateVerdict
from faultline.stats import binomial_tail, mcnemar_exact, paired_change


def decide_case(
    rule: GateRule, bar: float, failures: int, attempts: int, *, cases: int
) -> GateVerdict | None:
    """The verdict on one fixed failure at one look, or ``None`` to go on."""
    share = rule.alpha / len(rule.looks)
    if binomial_tail(failures, attempts, bar) <= share / (cases + 1):
        return GateVerdict.BLOCKED
    # At most ``failures`` failures is at least ``attempts - failures`` successes.
    if binomial_tail(attempts - failures, attempts, 1.0 - bar) <= share:
        return GateVerdict.PASSED
    return GateVerdict.CANNOT_TELL if attempts >= rule.looks[-1] else None


def decide_clean(
    rule: GateRule, fixed: int, broken: int, pairs: int, *, cases: int
) -> GateVerdict | None:
    """``broken`` counts pairs in which only the candidate failed, ``fixed`` the opposite."""
    if rule.clean_limit is None:
        return None
    loss = (broken - fixed) / pairs
    if loss > rule.clean_limit and mcnemar_exact(broken, fixed) <= rule.alpha / (cases + 1):
        return GateVerdict.BLOCKED
    if paired_change(fixed, broken, pairs).high <= rule.clean_limit:
        return GateVerdict.PASSED
    return GateVerdict.CANNOT_TELL


def overall(verdicts: Sequence[GateVerdict]) -> GateVerdict:
    """One block blocks; otherwise anything undecided leaves the whole gate undecided."""
    if GateVerdict.BLOCKED in verdicts:
        return GateVerdict.BLOCKED
    if not verdicts or GateVerdict.CANNOT_TELL in verdicts:
        return GateVerdict.CANNOT_TELL
    return GateVerdict.PASSED


def case_rates(rule: GateRule, bar: float, rate: float, *, cases: int) -> tuple[float, float]:
    """Exact probability that a case blocks and that it passes, at true failure rate ``rate``."""
    running = {0: 1.0}
    blocked = passed = 0.0
    attempts = 0
    for look in rule.looks:
        for _ in range(look - attempts):
            after: dict[int, float] = {}
            for failures, probability in running.items():
                after[failures] = after.get(failures, 0.0) + probability * (1 - rate)
                after[failures + 1] = after.get(failures + 1, 0.0) + probability * rate
            running = after
        attempts = look
        undecided: dict[int, float] = {}
        for failures, probability in running.items():
            verdict = decide_case(rule, bar, failures, attempts, cases=cases)
            if verdict is GateVerdict.BLOCKED:
                blocked += probability
            elif verdict is GateVerdict.PASSED:
                passed += probability
            else:
                undecided[failures] = probability
        running = undecided
    return blocked, passed
