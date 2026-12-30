import numpy as np
import pytest

from docscanner.homography import solve_homography, warp_perspective

SQUARE = np.array([[0, 0], [10, 0], [10, 10], [0, 10]], dtype=np.float64)


def test_recovers_a_known_homography() -> None:
    expected = np.array([[1.2, 0.1, 30], [-0.05, 0.9, 20], [0.001, 0.002, 1]])
    mapped = np.c_[SQUARE, np.ones(4)] @ expected.T
    destination = mapped[:, :2] / mapped[:, 2:]

    np.testing.assert_allclose(solve_homography(SQUARE, destination), expected, atol=1e-9)


@pytest.mark.parametrize(
    "corners",
    [
        [[0, 0], [0, 0], [10, 10], [0, 10]],
        [[0, 0], [5, 0], [10, 0], [0, 10]],
        [[3, 3], [3, 3], [3, 3], [3, 3]],
    ],
)
def test_rejects_degenerate_corners(corners: list[list[int]]) -> None:
    with pytest.raises(ValueError, match="degenerate"):
        solve_homography(np.array(corners), SQUARE)


@pytest.mark.parametrize("shape", [(5, 7), (5, 7, 3)])
def test_identity_reproduces_the_input(shape: tuple[int, ...]) -> None:
    image = np.random.default_rng(0).integers(0, 256, shape, dtype=np.uint8)

    np.testing.assert_array_equal(warp_perspective(image, np.eye(3), (7, 5)), image)


def test_shift_moves_a_marker_pixel() -> None:
    image = np.zeros((6, 6), dtype=np.uint8)
    image[1, 2] = 255
    shift = np.array([[1, 0, 3], [0, 1, 2], [0, 0, 1]], dtype=np.float64)

    warped = warp_perspective(image, shift, (6, 6))

    assert warped[3, 5] == 255
    assert warped.sum() == 255


def test_half_pixel_shift_interpolates() -> None:
    image = np.array([[0, 100, 200]], dtype=np.uint8)
    shift = np.array([[1, 0, -0.5], [0, 1, 0], [0, 0, 1]])

    np.testing.assert_array_equal(warp_perspective(image, shift, (2, 1)), [[50, 150]])
