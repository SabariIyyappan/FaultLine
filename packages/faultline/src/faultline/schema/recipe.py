"""Construction recipe: how to rebuild the simulator model (plan section 5.3)."""

from __future__ import annotations

from pydantic import Field, JsonValue

from faultline.schema._base import Contract


class ConstructionRecipe(Contract):
    """Everything needed to rebuild the same simulator model before loading any state.

    A physics snapshot can only be loaded into an identical model, so the recipe is captured
    separately from dynamic state.
    """

    builder: str = Field(description="Adapter-defined builder name, e.g. 'mujoco-toy/push'.")
    builder_version: str
    params: dict[str, JsonValue] = Field(
        default_factory=dict,
        description="Build-time parameters including every build-time perturbation.",
    )
    model_hash: str | None = Field(
        default=None, description="SHA-256 of the built model description, e.g. the MJCF XML."
    )
    asset_hashes: dict[str, str] = Field(default_factory=dict)
    render_backend: str | None = None
    image_size: tuple[int, int] | None = Field(default=None, description="(height, width).")
