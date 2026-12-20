from __future__ import annotations

from pathlib import Path

from faultline.adapters import EpisodeSpec
from faultline.capture import CaptureSession, describe_adapters
from faultline.divergence import calibrate, diagnose
from faultline.rollout import rollout
from faultline.schema import ChannelLayer, ConfirmationMethod, ConstructionRecipe
from faultline.stacks import load_stack
from faultline.store.index import CapsuleStore
from faultline_mujoco.env import ToyPushEnv
from faultline_mujoco.policy import ToyVisionPolicy


class CameraDriftEnv(ToyPushEnv):
    """Injected fault: the camera silently sits 4 cm off, whatever the recipe says.

    This mimics a renderer, asset, or calibration change between capture and replay.
    """

    def build(self, recipe: ConstructionRecipe) -> None:
        params = dict(recipe.params)
        params["camera_dx"] = float(params.get("camera_dx", 0.0)) + 0.04  # type: ignore[arg-type]
        drifted = recipe.model_copy(update={"params": params, "model_hash": None})
        super().build(drifted)


def test_injected_camera_fault_is_localised_and_confirmed(tmp_path: Path) -> None:
    stack = load_stack("mujoco-toy")
    with CapsuleStore(tmp_path) as store:
        session = CaptureSession(
            describe_adapters(stack.env, stack.policy),
            stack.oracles,
            store=store,
            persist_all=True,
        )
        rollout(
            stack.env,
            stack.policy,
            EpisodeSpec(episode_id="ok", seed=0, initial_state_id="init-0", max_steps=150),
            session,
            eval_id="toy",
        )
        capsule = session.results[0].capsule
    stack.close()
    assert capsule is not None
    assert capsule.manifest.outcome.success

    drifted = CameraDriftEnv()
    report = diagnose(drifted, ToyVisionPolicy(), capsule).report
    drifted.close()

    assert not report.outcome_reproduced
    assert report.first is not None
    assert report.first.channel == "image"
    assert report.first.layer is ChannelLayer.OBSERVATION
    assert report.first.step == 0
    assert report.confirmed == report.first
    assert report.confirmation_method is ConfirmationMethod.SUBSTITUTION


def test_toy_calibration_measures_zero_noise_floor(tmp_path: Path) -> None:
    stack = load_stack("mujoco-toy")
    specs = [
        EpisodeSpec(episode_id=f"c{i}", seed=i, initial_state_id="init-1", max_steps=40)
        for i in range(2)
    ]
    calibration = calibrate(stack, specs)
    stack.close()
    assert set(calibration.channels) >= {"sim_state", "image", "model_input", "executed_action"}
    assert all(c.noise_floor == 0.0 for c in calibration.channels.values())
    with CapsuleStore(tmp_path) as store:
        ref = store.save_calibration(calibration)
        assert store.get_calibration(ref[:10]) == calibration
        latest = store.latest_calibration("mujoco-toy")
        assert latest is not None
        assert latest[0] == ref
