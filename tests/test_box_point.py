"""box_to_point finds a person's centre from their image box and the camera's organized point cloud."""

from __future__ import annotations

import numpy as np
import pytest
from box_point import SURFACE_TO_CENTRE, box_to_point

HEIGHT, WIDTH = 240, 320


def _wall_with_person(person_distance: float, wall_distance: float) -> np.ndarray:
    """Organized cloud (x forward) of a wall, with a person covering columns 140-180."""
    cloud = np.zeros((HEIGHT, WIDTH, 3))
    cloud[:, :, 0] = wall_distance
    cloud[:, :, 1] = np.linspace(2.0, -2.0, WIDTH)
    cloud[:, 140:180, 0] = person_distance
    cloud[:, 140:180, 1] = 0.0
    return cloud


def test_the_person_is_found_in_front_of_the_wall_behind_them():
    cloud = _wall_with_person(3.0, 6.0)

    point = box_to_point(cloud, np.array([130.0, 40.0, 190.0, 220.0]), (HEIGHT, WIDTH))

    assert point is not None
    assert point[0] == pytest.approx(3.0 + SURFACE_TO_CENTRE)
    assert point[1] == pytest.approx(0.0)


def test_a_box_without_cloud_points_gives_no_point():
    cloud = np.full((HEIGHT, WIDTH, 3), np.nan)

    assert box_to_point(cloud, np.array([130.0, 40.0, 190.0, 220.0]), (HEIGHT, WIDTH)) is None


def test_a_cloud_smaller_than_the_image_is_scaled_to_it():
    cloud = _wall_with_person(2.0, 5.0)[::2, ::2]

    point = box_to_point(cloud, np.array([130.0, 40.0, 190.0, 220.0]), (HEIGHT, WIDTH))

    assert point is not None
    assert point[0] == pytest.approx(2.0 + SURFACE_TO_CENTRE)
