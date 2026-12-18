"""Tests for the parts of faultline-libero that do not need LIBERO installed."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from faultline_libero.observation import policy_observation, quat_to_axisangle
from faultline_libero.perturbations import PERTURBATION_SPACE, apply_scene_perturbation
from faultline_libero.setup import ensure_libero_config


def test_quat_to_axisangle_matches_robosuite_convention() -> None:
    identity = np.array([0.0, 0.0, 0.0, 1.0])
    assert np.allclose(quat_to_axisangle(identity), 0.0)
    half = np.sqrt(0.5)
    about_z = np.array([0.0, 0.0, half, half])  # 90 degrees about z, xyzw
    assert np.allclose(quat_to_axisangle(about_z), [0.0, 0.0, np.pi / 2], atol=1e-6)


def _raw() -> dict[str, np.ndarray]:
    image = np.arange(4 * 5 * 3, dtype=np.uint8).reshape(4, 5, 3)
    return {
        "agentview_image": image,
        "robot0_eye_in_hand_image": image.copy(),
        "robot0_eef_pos": np.array([0.1, 0.2, 0.3]),
        "robot0_eef_quat": np.array([0.0, 0.0, 0.0, 1.0]),
        "robot0_gripper_qpos": np.array([0.04, -0.04]),
    }


def test_policy_observation_rotates_images_and_builds_state() -> None:
    raw = _raw()
    arrays = policy_observation(raw)
    assert set(arrays) == {"image", "image2", "state"}
    assert np.array_equal(arrays["image"], raw["agentview_image"][::-1, ::-1])
    assert arrays["state"].dtype == np.float32
    assert np.allclose(arrays["state"], [0.1, 0.2, 0.3, 0, 0, 0, 0.04, -0.04])


def test_policy_observation_rejects_non_rgb_images() -> None:
    raw = _raw()
    raw["agentview_image"] = raw["agentview_image"].astype(np.float32)
    with pytest.raises(ValueError, match="HWC uint8"):
        policy_observation(raw)


class _Model:
    def __init__(self) -> None:
        self.cam_pos = np.zeros((3, 3))
        self.light_diffuse = np.ones((2, 3))


def test_scene_perturbation_moves_only_the_agent_camera_and_scales_lights() -> None:
    model = _Model()
    apply_scene_perturbation(model, 1, {"camera_dx": 0.05, "camera_dz": -0.02, "light_scale": 0.5})
    assert np.allclose(model.cam_pos[1], [0.05, 0.0, -0.02])
    assert np.allclose(model.cam_pos[[0, 2]], 0.0)
    assert np.allclose(model.light_diffuse, 0.5)


def test_scene_perturbation_rejects_out_of_bounds_values() -> None:
    with pytest.raises(ValueError, match="out of bounds"):
        apply_scene_perturbation(_Model(), 0, {"camera_dx": 1.0})
    nominal = PERTURBATION_SPACE.nominal_point().values
    model = _Model()
    apply_scene_perturbation(model, 0, nominal)
    assert np.allclose(model.cam_pos, 0.0)
    assert np.allclose(model.light_diffuse, 1.0)


def test_libero_config_is_written_without_prompting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = tmp_path / "site" / "libero"
    (fake / "libero").mkdir(parents=True)
    (fake / "__init__.py").write_text("")
    monkeypatch.syspath_prepend(str(tmp_path / "site"))
    monkeypatch.setenv("LIBERO_CONFIG_PATH", str(tmp_path / "config"))
    config = ensure_libero_config()
    text = config.read_text()
    assert f"bddl_files: {fake / 'libero' / 'bddl_files'}" in text
    assert "init_states:" in text
    config.write_text("custom\n")
    assert ensure_libero_config().read_text() == "custom\n"
