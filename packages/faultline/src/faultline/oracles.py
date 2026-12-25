"""Built-in failure oracles (plan section 8.4)."""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass

import numpy as np

from faultline.adapters import Array, OracleVerdict, StepOutput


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


@dataclass
class _Tracked:
    """What the oracle remembers about one object."""

    rest_height: float
    offsets: deque[float]
    held: bool = False
    held_step: int = 0
    held_height: float = 0.0
    held_offset: float = 0.0


class DroppedObjectOracle:
    """Flags failed rollouts in which an object left the gripper and fell (ADR 0013).

    ``positions`` maps a step to the position of every movable object, and ``gripper`` to the
    gripper's position, both in meters with height last.
    """

    name = "dropped_object"

    def __init__(
        self,
        positions: Callable[[StepOutput], Mapping[str, Array]],
        gripper: Callable[[StepOutput], Array],
        *,
        lift: float = 0.03,
        fall: float = 0.03,
        slip: float = 0.03,
        steady: float = 0.01,
        steady_steps: int = 5,
        reach: float = 0.20,
        window: int = 20,
    ) -> None:
        self._positions, self._gripper = positions, gripper
        self._lift, self._fall, self._slip = lift, fall, slip
        self._steady, self._steady_steps = steady, steady_steps
        self._reach, self._window = reach, window
        self._tracked: dict[str, _Tracked] = {}
        self.drops: list[tuple[int, str]] = []
        """``(step, object)`` of every drop in the current episode."""

    def reset(self) -> None:
        self._tracked = {}
        self.drops = []

    def observe(self, step: int, output: StepOutput) -> None:
        gripper = np.asarray(self._gripper(output), dtype=np.float64)
        for name, value in self._positions(output).items():
            position = np.asarray(value, dtype=np.float64)
            height = float(position[-1])
            offset = math.dist(position, gripper)
            item = self._tracked.get(name)
            if item is None:
                item = _Tracked(height, deque(maxlen=self._steady_steps))
                self._tracked[name] = item
            item.offsets.append(offset)
            steady = (
                len(item.offsets) == self._steady_steps
                and max(item.offsets) - min(item.offsets) <= self._steady
                and offset <= self._reach
            )
            if steady and (item.held or height - item.rest_height >= self._lift):
                item.held = True
                item.held_step, item.held_height, item.held_offset = step, height, offset
            elif item.held:
                if step - item.held_step > self._window:
                    item.held = False
                elif (
                    abs(offset - item.held_offset) >= self._slip
                    and item.held_height - height >= self._fall
                ):
                    item.held = False
                    self.drops.append((step, name))

    def verdict(self, success: bool, termination_reason: str) -> OracleVerdict | None:
        if success or not self.drops:
            return None
        return OracleVerdict(oracle=self.name, failure_mode="dropped_object")
