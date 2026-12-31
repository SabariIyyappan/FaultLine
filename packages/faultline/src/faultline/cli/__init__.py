"""Command-line interface for FaultLine: one module per group of commands."""

from faultline.cli._shared import app

# Importing a module adds its commands. The order is the order in `faultline --help`.
from faultline.cli import capture, replay, confirm, repair, compare, adapter, about  # isort: skip

__all__ = ["about", "adapter", "app", "capture", "compare", "confirm", "repair", "replay"]
