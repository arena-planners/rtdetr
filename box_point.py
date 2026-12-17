"""Turn a person's image box into one 3D point, using the camera's organized point cloud."""

from __future__ import annotations

import numpy as np

SURFACE_TO_CENTRE = 0.15  # m, the camera sees a person's front, about this far in front of their centre
MIN_POINTS = 5


def box_to_point(cloud: np.ndarray, box: np.ndarray, image_size: tuple[int, int]) -> np.ndarray | None:
    """The (3,) centre of the person in box (x1, y1, x2, y2 image pixels), or None without enough cloud points."""
    image_height, image_width = image_size
    scale_x = cloud.shape[1] / image_width
    scale_y = cloud.shape[0] / image_height
    x1, y1, x2, y2 = box
    width, height = x2 - x1, y2 - y1
    # The torso: the middle of the box, away from the background beside the body and the floor between the legs.
    left = int((x1 + 0.3 * width) * scale_x)
    right = int(np.ceil((x1 + 0.7 * width) * scale_x))
    top = int((y1 + 0.2 * height) * scale_y)
    bottom = int(np.ceil((y1 + 0.6 * height) * scale_y))
    points = cloud[top:bottom, left:right].reshape(-1, 3)
    points = points[np.isfinite(points).all(axis=1)]
    if len(points) < MIN_POINTS:
        return None
    distances = np.linalg.norm(points, axis=1)
    nearest_half = points[distances <= np.median(distances)]  # the person, not the wall behind them
    surface = np.median(nearest_half, axis=0)
    return surface * (1 + SURFACE_TO_CENTRE / np.linalg.norm(surface))
