"""FaultLine: replayable failure capsules for learned robot policies."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from faultline.recorder import Recorder

__version__ = "0.1.0"

__all__ = ["Recorder", "__version__"]


def __getattr__(name: str) -> object:
    # Imported on first use, so `import faultline` and the CLI stay fast.
    if name == "Recorder":
        from faultline.recorder import Recorder

        return Recorder
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
