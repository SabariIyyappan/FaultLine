from __future__ import annotations

import numpy as np

from faultline_pusht.perturbations import PERTURBATION_SPACE, perturb_image

IMAGE = np.random.default_rng(0).integers(0, 256, (2, 96, 96, 3), dtype=np.uint8)


def test_nominal_changes_nothing() -> None:
    assert perturb_image(IMAGE, PERTURBATION_SPACE.nominal_point().values) is IMAGE


def test_colours() -> None:
    dark = perturb_image(IMAGE, {"brightness": 0.5, "blue": 0.5})
    assert np.abs(dark[..., 0] - IMAGE[..., 0] * 0.5).max() <= 0.5
    assert np.abs(dark[..., 2] - IMAGE[..., 2] * 0.25).max() <= 0.5
    assert perturb_image(np.full((4, 4, 3), 250, np.uint8), {"brightness": 1.5}).max() == 255


def test_shift_moves_right_and_down() -> None:
    moved = perturb_image(IMAGE, {"shift_x": 3, "shift_y": -2})
    np.testing.assert_array_equal(moved[:, :-2, 3:], IMAGE[:, 2:, :-3])
    np.testing.assert_array_equal(moved[:, 0, :3], np.repeat(IMAGE[:, 2, :1], 3, axis=1))


def test_single_images_and_stacks_agree() -> None:
    values = {"red": 0.4, "shift_x": -5}
    np.testing.assert_array_equal(perturb_image(IMAGE, values)[1], perturb_image(IMAGE[1], values))
