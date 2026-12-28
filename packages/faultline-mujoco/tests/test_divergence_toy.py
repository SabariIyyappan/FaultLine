from __future__ import annotations

from pathlib import Path

import mujoco

from faultline.adapters import EpisodeSpec, Observation
from faultline.capture import CaptureSession, describe_adapters
from faultline.divergence import calibrate, diagnose
from faultline.rollout import rollout
from faultline.schema import (
    ChannelLayer,
    ConfirmationMethod,
    ConstructionRecipe,
    ReproductionVerdict,
    ResetStatus,
)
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
    assert report.verdict is ReproductionVerdict.EXPLAINED


class SoftResetEnv(ToyPushEnv):
    """Injected fault: reset puts the positions back but not the velocities."""

    def reset(self, seed: int, initial_state_id: str | None = None) -> Observation:
        velocity = self._data.qvel.copy()
        super().reset(seed, initial_state_id)
        self._data.qvel[:] = velocity
        mujoco.mj_forward(self._model, self._data)  # pyright: ignore[reportAttributeAccessIssue]
        return self._observe(self._default_draw())


def test_injected_reset_fault_is_reported_and_a_sound_reset_is_not(tmp_path: Path) -> None:
    stack = load_stack("mujoco-toy")
    with CapsuleStore(tmp_path) as store:
        session = CaptureSession(
            describe_adapters(stack.env, stack.policy), stack.oracles, store=store, persist_all=True
        )
        spec = EpisodeSpec(episode_id="ok", seed=0, initial_state_id="init-0", max_steps=150)
        rollout(stack.env, stack.policy, spec, session, eval_id="toy")
        capsule = session.results[0].capsule
    assert capsule is not None
    sound = diagnose(stack.env, stack.policy, capsule, check_reset=True).report
    stack.close()
    assert sound.reset is not None
    assert sound.reset.after_use.status is ResetStatus.CONSISTENT
    assert sound.reset.saved_start.status is ResetStatus.CONSISTENT

    faulty = SoftResetEnv()
    report = diagnose(faulty, ToyVisionPolicy(), capsule, check_reset=True).report
    faulty.close()
    # The restore hides the fault from the rerun, so only the reset check can report it.
    assert report.verdict is ReproductionVerdict.REPRODUCED
    assert not report.diverged
    assert report.reset is not None
    assert report.reset.after_use.status is ResetStatus.DIFFERENT
    assert "physics" in {d.name for d in report.reset.after_use.differences}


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
