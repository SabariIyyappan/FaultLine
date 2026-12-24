"""What usually causes each failed conformance check, in plain words."""

from __future__ import annotations

_HONEST = "or declare the capability False"

HINTS: dict[str, str] = {
    "identity_stable": (
        "identity() or recipe() contains something that changes between runs, such as a time, a "
        "random name, or a temporary path"
    ),
    "recipe_deterministic": (
        "recipe() contains a changing value, or a perturbation is not written into params"
    ),
    "reset_repeatable": (
        "pass the seed to every random generator and clear state left over from the last episode, "
        + _HONEST
    ),
    "reset_after_use": (
        "reset() keeps something from the last episode, such as velocities, controller or gripper "
        "state, or a scene that is reused instead of rebuilt; clear it, " + _HONEST
    ),
    "physics_deterministic": (
        "the simulator has randomness reset() does not control, or state left over from the last "
        f"episode; fix it, {_HONEST}"
    ),
    "snapshot_restore": (
        "snapshot() misses some state. Often forgotten: velocities, contacts and solver caches, "
        "counters, random state, controller state, and anything your adapter remembers. An engine's "
        "own save function may also leave things out. Add the state, save the seed and all actions "
        "and repeat them instead, " + _HONEST
    ),
    "probe_moves_scene": "use --steps to make the probe episode reach the objects",
    "step_draws_reported": (
        "return the random draws in StepOutput.perturbation_draws, or declare "
        "step_perturbations=False"
    ),
    "inference_deterministic": (
        "reset() leaves model state behind, or the model uses randomness the given input does not "
        f"control; fix it, {_HONEST}"
    ),
    "stochastic_input_control": (
        "infer() must use the given stochastic input and return the same value. If the sampler "
        "draws noise several times, use a seed as the stochastic input"
    ),
    "channels_declared": "return every declared channel under the same name, each name once",
    "model_input_exposed": (
        "give one policy channel the layer MODEL_INPUT, or declare exposes_model_input=False"
    ),
    "action_chunk_shape": (
        "infer() must return the whole chunk as (chunk_size, action_dim), matching identity()"
    ),
    "lifecycle_and_resume": "reset() does not fully clean up after an interrupted episode",
    "records_valid": "the detail above names the output that could not be stored or replayed",
    "capabilities_verified": "fix the failed checks above, or declare these capabilities False",
}
