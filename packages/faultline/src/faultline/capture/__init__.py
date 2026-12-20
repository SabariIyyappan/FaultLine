"""Capture: observe rollouts and persist flagged ones as capsules."""

from faultline.capture.join import JoinError, validate_join
from faultline.capture.session import (
    CaptureResult,
    CaptureSession,
    StackDescription,
    describe_adapters,
)

__all__ = [
    "CaptureResult",
    "CaptureSession",
    "JoinError",
    "StackDescription",
    "describe_adapters",
    "validate_join",
]
