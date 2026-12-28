# pyright: reportAttributeAccessIssue=false
"""A renderer that can be closed while another one is in use."""

from __future__ import annotations

import weakref
from typing import Any

import mujoco


class IsolatedRenderer(mujoco.Renderer):
    """Frees its graphics objects in its own context, then switches back.

    Older MuJoCo versions (seen in 3.17, fixed in 4.2) free them in whichever context is current.
    With two environments open, closing one then deleted the textures and buffers of the other,
    whose next images were garbage. The garbage collector can close a renderer at any moment, so
    the context in use must also be current again afterwards.
    """

    _in_use: weakref.ref[IsolatedRenderer] | None = None

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        IsolatedRenderer._in_use = weakref.ref(self)
        super().__init__(*args, **kwargs)

    def render(self, *args: Any, **kwargs: Any) -> Any:
        IsolatedRenderer._in_use = weakref.ref(self)
        return super().render(*args, **kwargs)

    def close(self) -> None:
        # Missing if the constructor failed.
        context = getattr(self, "_gl_context", None)
        if context is not None:
            context.make_current()
        super().close()
        other = IsolatedRenderer._in_use() if IsolatedRenderer._in_use else None
        if other is not None and other is not self:
            context = getattr(other, "_gl_context", None)
            if context is not None:
                context.make_current()
