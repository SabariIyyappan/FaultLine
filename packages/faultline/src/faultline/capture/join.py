"""Join env-side and policy-side records captured at separate points (plan section 4.1).

When the policy and the environment run separately (for example a model server and a simulator
container) the two streams are produced by different processes. A capsule is only written if they
align exactly.
"""

from __future__ import annotations

from collections.abc import Sequence
from itertools import pairwise

from faultline.schema import InferenceRecord, StepRecord


class JoinError(ValueError):
    """Env-side and policy-side records do not describe the same rollout."""


def validate_join(steps: Sequence[StepRecord], inference: Sequence[InferenceRecord]) -> None:
    """Raise :class:`JoinError` unless the two record streams align.

    Rules: all records share one ``eval_id`` and ``episode_id``; sequence numbers are unique and
    increasing across both streams; steps are contiguous; every inference precedes the steps of
    its chunk and starts at the first step of that chunk; every step belongs to a chunk that has
    an inference record (when any inference was captured). The one exception is steps taken before
    the first inference, for example while a simulator settles.
    """
    keys = [r.key for r in steps] + [r.key for r in inference]
    if not keys:
        return
    runs = {(k.eval_id, k.episode_id) for k in keys}
    if len(runs) != 1:
        raise JoinError(f"records from more than one episode: {sorted(runs)}")

    seqs = sorted(k.seq for k in keys)
    if len(set(seqs)) != len(seqs):
        raise JoinError("duplicate sequence numbers")

    if steps:
        first = steps[0].key.step
        if [r.key.step for r in steps] != list(range(first, first + len(steps))):
            raise JoinError("env-side steps are not contiguous")
        if any(a.key.seq >= b.key.seq for a, b in pairwise(steps)):
            raise JoinError("env-side sequence numbers are not increasing")

    if not inference:
        return
    chunk_start = {r.key.chunk_index: r for r in inference}
    if len(chunk_start) != len(inference):
        raise JoinError("more than one inference record for a chunk")
    first_inferred = min(chunk_start)
    first_step: dict[int, StepRecord] = {}
    for record in steps:
        first_step.setdefault(record.key.chunk_index, record)
    for chunk_index, step_record in first_step.items():
        infer = chunk_start.get(chunk_index)
        if infer is None:
            if chunk_index < first_inferred:
                continue
            raise JoinError(f"chunk {chunk_index} has steps but no inference record")
        if infer.key.step != step_record.key.step:
            raise JoinError(f"chunk {chunk_index}: inference step does not match its first step")
        if infer.key.seq >= step_record.key.seq:
            raise JoinError(f"chunk {chunk_index}: inference does not precede its steps")
