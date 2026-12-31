import unittest
from importlib.util import find_spec

import gymnasium as gym
import numpy as np

from src.controller import LaneController
from src.scenarios import LIDAR_RANGE, SEEDS


class SpeedAssistTests(unittest.TestCase):
    def test_clear_and_adjacent_traffic_leave_pedal_unchanged(self):
        controller = LaneController()
        obs = np.ones(259)
        self.assertEqual(controller.limit_pedal(.6, 8, obs), .6)
        obs[-240 + 7] = 12 / LIDAR_RANGE
        self.assertEqual(controller.limit_pedal(.6, 8, obs), .6)

    def test_following_preserves_stronger_braking_and_handles_both_sides(self):
        controller = LaneController()
        for ray in (-1, 1):
            obs = np.ones(259)
            obs[-240 + ray % 240] = 16 / LIDAR_RANGE
            pedal = controller.limit_pedal(.8, 8, obs)
            self.assertTrue(-.8 < pedal < 0)
            self.assertEqual(controller.limit_pedal(-.8, 8, obs), -.8)
            obs[-240 + ray % 240] = 7 / LIDAR_RANGE
            self.assertEqual(controller.limit_pedal(.8, 8, obs), -1)


HAS_PPO = find_spec("stable_baselines3") is not None
if HAS_PPO:
    from src.ppo import lane_assisted_action
    # Test discovery must load PyTorch before another test starts Panda3D on Windows.
    from src.train import TrainingScenarios


@unittest.skipUnless(HAS_PPO, "requires the optional PPO environment")
class TrainingScenarioTests(unittest.TestCase):
    def test_assist_corrects_both_directions_without_changing_pedals(self):
        obs = np.full((5, 259), .5)
        obs[:2, 8] = [.25, .75]
        obs[2:4, 2] = [0, 1]
        action = np.tile([0., -.2], (5, 1))
        assisted = lane_assisted_action(action, obs)
        np.testing.assert_allclose(assisted[:, 0], [-.2, .2, -1, 1, 0])
        np.testing.assert_array_equal(assisted[:, 1], action[:, 1])
        np.testing.assert_array_equal(action[:, 0], 0)

    def test_seeded_cycles_cover_the_training_split(self):
        class SeedEcho(gym.Env):
            def reset(self, *, seed=None):
                return seed, {}

        def draw(seed):
            env = TrainingScenarios(SeedEcho())
            first, _ = env.reset(seed=seed)
            return [first, *(env.reset()[0] for _ in range(len(SEEDS["train"]) - 1))]

        first = draw(42)
        self.assertEqual(first, draw(42))
        self.assertNotEqual(first, draw(43))
        self.assertEqual(sorted(first), list(SEEDS["train"]))
