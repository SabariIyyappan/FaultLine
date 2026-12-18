"""Built-in failure oracles (plan section 8.4)."""

from __future__ import annotations

from faultline.adapters import OracleVerdict, StepOutput


class TaskOutcomeOracle:
    """Flags every rollout that did not succeed; the failure mode is the termination reason."""

    name = "task_outcome"

    def reset(self) -> None:
        pass

    def observe(self, step: int, output: StepOutput) -> None:
        pass

    def verdict(self, success: bool, termination_reason: str) -> OracleVerdict | None:
        if success:
            return None
        return OracleVerdict(oracle=self.name, failure_mode=termination_reason)


class NearMissOracle:
    """Flags successes that only happened in the last ``fraction`` of the step budget."""

    name = "near_miss"

    def __init__(self, max_steps: int, fraction: float = 0.1) -> None:
        self._threshold = int(max_steps * (1.0 - fraction))
        self._last_step = 0

    def reset(self) -> None:
        self._last_step = 0

    def observe(self, step: int, output: StepOutput) -> None:
        self._last_step = step

    def verdict(self, success: bool, termination_reason: str) -> OracleVerdict | None:
        if success and self._last_step >= self._threshold:
            return OracleVerdict(oracle=self.name, failure_mode="late_success", is_failure=False)
        return None
