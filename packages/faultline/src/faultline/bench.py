"""Measure capture overhead and capsule size (plan section 4.1)."""

from __future__ import annotations

import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

from faultline.adapters import EpisodeSpec
from faultline.capture import CaptureSession, describe_adapters
from faultline.rollout import NullObserver, rollout
from faultline.stacks import Stack
from faultline.store.index import CapsuleStore


@dataclass(frozen=True)
class CaptureBenchmark:
    episodes: int
    baseline_seconds: float
    capture_seconds: float
    mean_capsule_bytes: float

    @property
    def overhead(self) -> float:
        """Relative slowdown of capture versus an uninstrumented rollout, including writes."""
        return self.capture_seconds / self.baseline_seconds - 1.0


def _dir_size(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def benchmark_capture(stack: Stack, specs: list[EpisodeSpec]) -> CaptureBenchmark:
    """Run every episode uninstrumented and with capture of every episode persisted."""
    baseline = 0.0
    for spec in specs:
        start = time.perf_counter()
        rollout(stack.env, stack.policy, spec, NullObserver(), eval_id="bench-baseline")
        baseline += time.perf_counter() - start

    with tempfile.TemporaryDirectory() as tmp, CapsuleStore(Path(tmp)) as store:
        session = CaptureSession(
            describe_adapters(stack.env, stack.policy),
            stack.oracles,
            store=store,
            persist_all=True,
        )
        captured = 0.0
        for spec in specs:
            start = time.perf_counter()
            rollout(stack.env, stack.policy, spec, session, eval_id="bench-capture")
            captured += time.perf_counter() - start
        sizes = [_dir_size(r.capsule.path) for r in session.results if r.capsule is not None]
    return CaptureBenchmark(
        episodes=len(specs),
        baseline_seconds=baseline,
        capture_seconds=captured,
        mean_capsule_bytes=sum(sizes) / max(len(sizes), 1),
    )
