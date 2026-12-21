# pyright: reportMissingTypeStubs=false, reportUnknownParameterType=false, reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# pyarrow ships without type stubs; strict "unknown type" checks are relaxed for this module only.
"""Parquet encoding of step and inference records."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from faultline.schema import InferenceRecord, JoinKey, StepRecord

_CH = "ch."
_KEY_FIELDS = [
    pa.field("eval_id", pa.string()),
    pa.field("episode_id", pa.string()),
    pa.field("step", pa.int64()),
    pa.field("chunk_index", pa.int64()),
    pa.field("seq", pa.int64()),
    pa.field("timestamp", pa.float64()),
]
_VEC = pa.list_(pa.float64())
_MAT = pa.list_(pa.list_(pa.float64()))


def _channel_names(records: Sequence[StepRecord] | Sequence[InferenceRecord]) -> list[str]:
    names: set[str] = set()
    for record in records:
        names.update(record.channels)
    return sorted(names)


def _key_columns(records: Sequence[StepRecord] | Sequence[InferenceRecord]) -> dict[str, list[Any]]:
    return {
        "eval_id": [r.key.eval_id for r in records],
        "episode_id": [r.key.episode_id for r in records],
        "step": [r.key.step for r in records],
        "chunk_index": [r.key.chunk_index for r in records],
        "seq": [r.key.seq for r in records],
        "timestamp": [r.timestamp for r in records],
    }


def _channel_fields(names: list[str]) -> list[pa.Field]:
    return [pa.field(_CH + name, _VEC) for name in names]


def _write(path: Path, table: pa.Table) -> None:
    pq.write_table(table, path, compression="zstd", write_statistics=False)


def write_steps(path: Path, records: Sequence[StepRecord]) -> None:
    names = _channel_names(records)
    columns = _key_columns(records)
    columns["executed_action"] = [list(r.executed_action) for r in records]
    columns["perturbation_draws"] = [list(r.perturbation_draws) for r in records]
    columns["reward"] = [r.reward for r in records]
    columns["done"] = [r.done for r in records]
    for name in names:
        columns[_CH + name] = [
            list(r.channels[name]) if name in r.channels else None for r in records
        ]
    schema = pa.schema(
        [
            *_KEY_FIELDS,
            pa.field("executed_action", _VEC),
            pa.field("perturbation_draws", _VEC),
            pa.field("reward", pa.float64()),
            pa.field("done", pa.bool_()),
            *_channel_fields(names),
        ]
    )
    _write(path, pa.Table.from_pydict(columns, schema=schema))


def write_inference(path: Path, records: Sequence[InferenceRecord]) -> None:
    names = _channel_names(records)
    columns = _key_columns(records)
    columns["stochastic_input_ref"] = [r.stochastic_input_ref for r in records]
    columns["predicted_chunk"] = [[list(row) for row in r.predicted_chunk] for r in records]
    columns["arrival_delay_steps"] = [r.arrival_delay_steps for r in records]
    for name in names:
        columns[_CH + name] = [
            list(r.channels[name]) if name in r.channels else None for r in records
        ]
    schema = pa.schema(
        [
            *_KEY_FIELDS,
            pa.field("stochastic_input_ref", pa.string()),
            pa.field("predicted_chunk", _MAT),
            pa.field("arrival_delay_steps", pa.int64()),
            *_channel_fields(names),
        ]
    )
    _write(path, pa.Table.from_pydict(columns, schema=schema))


def _key(row: dict[str, Any]) -> JoinKey:
    return JoinKey(
        eval_id=row["eval_id"],
        episode_id=row["episode_id"],
        step=row["step"],
        chunk_index=row["chunk_index"],
        seq=row["seq"],
    )


def _channels(row: dict[str, Any]) -> dict[str, tuple[float, ...]]:
    return {
        column[len(_CH) :]: tuple(value)
        for column, value in row.items()
        if column.startswith(_CH) and value is not None
    }


def read_steps(path: Path) -> list[StepRecord]:
    rows: list[dict[str, Any]] = pq.read_table(path).to_pylist()
    return [
        StepRecord(
            key=_key(row),
            timestamp=row["timestamp"],
            executed_action=tuple(row["executed_action"]),
            perturbation_draws=tuple(row["perturbation_draws"]),
            reward=row["reward"],
            done=row["done"],
            channels=_channels(row),
        )
        for row in rows
    ]


def read_inference(path: Path) -> list[InferenceRecord]:
    rows: list[dict[str, Any]] = pq.read_table(path).to_pylist()
    return [
        InferenceRecord(
            key=_key(row),
            timestamp=row["timestamp"],
            stochastic_input_ref=row["stochastic_input_ref"],
            predicted_chunk=tuple(tuple(r) for r in row["predicted_chunk"]),
            # Absent in capsules written before schema 0.2.0.
            arrival_delay_steps=row.get("arrival_delay_steps"),
            channels=_channels(row),
        )
        for row in rows
    ]
