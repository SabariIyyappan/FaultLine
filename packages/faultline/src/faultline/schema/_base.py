"""Base model shared by every FaultLine contract."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict

SCHEMA_VERSION = "0.2.0"
"""Version of the capsule and report schemas defined in this package."""


class Contract(BaseModel):
    """Immutable, strict base for all shared contracts.

    Unknown fields are rejected so that schema drift is caught at load time instead of being
    silently dropped.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=False)
