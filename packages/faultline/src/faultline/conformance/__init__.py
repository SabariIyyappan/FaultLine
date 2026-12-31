"""Adapter conformance kit: verify what adapters declare."""

from faultline.conformance.hints import HINTS
from faultline.conformance.kit import (
    AdapterContractError,
    check_adapters,
    report_applies,
    stack_fingerprint,
)

__all__ = [
    "HINTS",
    "AdapterContractError",
    "check_adapters",
    "report_applies",
    "stack_fingerprint",
]
