import unittest
from types import SimpleNamespace

import numpy as np

from src.experiment007 import assist, preview
from src.scenarios import LIDAR_RANGE, LIDAR_RAYS


class PreviewTests(unittest.TestCase):
    def setUp(self):
        self.obs = np.ones(LIDAR_RAYS)
        self.action = np.array([0., .6])

    def test_curve_across_lane_boundary_and_angle_wrap(self):
        lane = SimpleNamespace(length=10, local_coordinates=lambda p: (9, .1),
                               heading_theta_at=lambda s: np.pi - .05,
                               position=lambda s, d: np.array([10., 0.]))
        nxt = SimpleNamespace(length=20, heading_theta_at=lambda s: -np.pi + .05,
                              position=lambda s, d: np.array([10., 0.]))
        vehicle = SimpleNamespace(lane=lane, speed=5, heading_theta=np.pi - .05,
                                  position=None, navigation=SimpleNamespace(next_ref_lanes=[nxt]))
        np.testing.assert_allclose(preview(vehicle), [.1, 0., .1 / 3])

    def test_symmetric_correction_and_curve_speed_limit(self):
        for sign in (-1, 1):
            result, _, _ = assist(self.action, 8, (sign*.2, 0., sign*.1), self.obs)
            self.assertGreater(sign * result[0], 0)
            self.assertLess(result[1], 0)
            self.assertTrue(np.all(np.abs(result) <= 1))
        np.testing.assert_array_equal(self.action, [0., .6])

    def test_flanks_and_clear_adjacent_lane(self):
        for ray in (60, 180):
            for distance, expected in ((1.3, True), (3., False)):
                obs = self.obs.copy()
                obs[ray] = distance / LIDAR_RANGE
                result, _, flank = assist(self.action, 8, (0., 0., 0.), obs)
                self.assertEqual(flank, expected)
                self.assertEqual(result[1], -.3 if expected else .6)

    def test_close_obstacle_outside_original_cone(self):
        self.obs[10] = 4 / LIDAR_RANGE
        result, gap, _ = assist(self.action, 8, (0., 0., 0.), self.obs)
        self.assertLess(gap, 4)
        self.assertEqual(result[1], -1.)
        result, _, _ = assist(np.array([0., -.9]), 8, (0., 0., 0.), np.ones(LIDAR_RAYS))
        self.assertEqual(result[1], -.9)
