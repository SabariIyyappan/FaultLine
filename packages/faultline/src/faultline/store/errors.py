"""Errors raised by the capsule store."""

from __future__ import annotations


class CapsuleError(Exception):
    """Base class for capsule store errors."""


class CapsuleIntegrityError(CapsuleError):
    """A capsule failed verification: tampered, corrupted, or unsafe."""


class CapsuleNotFoundError(CapsuleError, KeyError):
    """No capsule matches the given ID, alias, or prefix."""


class AmbiguousCapsuleRefError(CapsuleError, KeyError):
    """A capsule ID prefix matches more than one capsule."""
