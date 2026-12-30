"""Perspective correction written from scratch: DLT homography and inverse-mapping warp."""

from __future__ import annotations

import numpy as np

# Rows of the output processed at once, to bound memory on large photos.
_ROWS_PER_BLOCK = 256


def _normalization_matrix(points: np.ndarray) -> np.ndarray:
    """Hartley normalization: centroid to the origin, mean distance from it to sqrt(2)."""

    centroid = points.mean(axis=0)
    mean_distance = np.linalg.norm(points - centroid, axis=1).mean()
    if mean_distance == 0:
        raise ValueError("degenerate points: all four coincide")
    scale = np.sqrt(2) / mean_distance
    return np.array([[scale, 0, -scale * centroid[0]], [0, scale, -scale * centroid[1]], [0, 0, 1]])


def solve_homography(source: np.ndarray, destination: np.ndarray) -> np.ndarray:
    """Return the 3x3 matrix H, with H[2, 2] == 1, that maps four source points to four destination points."""

    source = np.asarray(source, dtype=np.float64)
    destination = np.asarray(destination, dtype=np.float64)
    if source.shape != (4, 2) or destination.shape != (4, 2):
        raise ValueError("source and destination must both have shape (4, 2)")

    t_source = _normalization_matrix(source)
    t_destination = _normalization_matrix(destination)
    src = source * t_source[0, 0] + t_source[:2, 2]
    dst = destination * t_destination[0, 0] + t_destination[:2, 2]

    # Each correspondence gives two linear equations in the nine entries of H.
    rows = []
    for (x, y), (u, v) in zip(src, dst):
        rows.append([-x, -y, -1, 0, 0, 0, u * x, u * y, u])
        rows.append([0, 0, 0, -x, -y, -1, v * x, v * y, v])

    _, singular_values, vt = np.linalg.svd(np.array(rows))
    normalized = vt[-1].reshape(3, 3)
    # A second null direction means H is not unique; a singular H collapses the plane.
    if singular_values[-1] <= 1e-9 * singular_values[0] or abs(np.linalg.det(normalized)) <= 1e-9:
        raise ValueError("degenerate points: no invertible homography (repeated or collinear corners)")

    matrix = np.linalg.inv(t_destination) @ normalized @ t_source
    return matrix / matrix[2, 2]


def warp_perspective(image: np.ndarray, matrix: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Warp a uint8 image by ``matrix`` into ``size`` (width, height), with bilinear sampling and a black border."""

    width, height = size
    source_height, source_width = image.shape[:2]
    inverse = np.linalg.inv(matrix)
    channels = image.reshape(source_height, source_width, -1)
    # One black pixel on every side, so samples at the edge blend with the border.
    padded = np.pad(channels, ((1, 1), (1, 1), (0, 0))).astype(np.float64)
    output = np.zeros((height, width, channels.shape[2]), dtype=np.uint8)

    for top in range(0, height, _ROWS_PER_BLOCK):
        y, x = np.mgrid[top : min(top + _ROWS_PER_BLOCK, height), 0:width]
        # Inverse mapping: ask where each output pixel comes from, so no holes appear.
        sx, sy, w = np.tensordot(inverse, np.stack([x, y, np.ones_like(x)]), axes=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            sx, sy = sx / w, sy / w
        inside = (sx > -1) & (sx < source_width) & (sy > -1) & (sy < source_height)
        sx, sy = sx[inside], sy[inside]

        x0, y0 = np.floor(sx).astype(np.intp), np.floor(sy).astype(np.intp)
        fx, fy = (sx - x0)[:, None], (sy - y0)[:, None]
        x0, y0 = x0 + 1, y0 + 1  # account for the padding
        x1 = np.minimum(x0 + 1, source_width + 1)
        y1 = np.minimum(y0 + 1, source_height + 1)

        upper = padded[y0, x0] * (1 - fx) + padded[y0, x1] * fx
        lower = padded[y1, x0] * (1 - fx) + padded[y1, x1] * fx
        output[top : top + inside.shape[0]][inside] = np.rint(upper * (1 - fy) + lower * fy)

    return output.reshape((height, width) + image.shape[2:])
