"""Capture: observe rollouts and persist flagged ones as capsules."""

from faultline.capture.join import JoinError, validate_join
from faultline.capture.session import CaptureResult, CaptureSession

__all__ = ["CaptureResult", "CaptureSession", "JoinError", "validate_join"]
