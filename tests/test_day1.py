import unittest
from types import SimpleNamespace

import numpy as np

from src.controller import LaneController
from src.evaluate import Episode, applied_controls, summarize
from src.scenarios import SEEDS, make_env


class StraightLane:
    length = 100

    def local_coordinates(self, position):
        return position

    def position(self, longitudinal, lateral):
        return np.array([longitudinal, lateral])


class DayOneTests(unittest.TestCase):
    def test_scenario_splits_are_disjoint(self):
        all_seeds = [seed for seeds in SEEDS.values() for seed in seeds]
        self.assertEqual(len(all_seeds), len(set(all_seeds)))
        self.assertGreaterEqual(len(SEEDS["test"]), 50)

    def test_controller_follows_lane_and_brakes_for_obstacle(self):
        lane = StraightLane()
        vehicle = SimpleNamespace(
            lane=lane, position=np.array([10, 1]), speed=8, heading_theta=0,
            navigation=SimpleNamespace(current_ref_lanes=[lane], next_ref_lanes=None),
        )
        controller = LaneController()
        observation = np.ones(259, dtype=np.float32)
        steering, throttle = controller.act(vehicle, observation)
        self.assertLess(steering, 0)
        self.assertGreater(throttle, 0)
        observation[-240] = 0.08
        action = controller.act(vehicle, observation)
        self.assertEqual(float(action[1]), -1)
        self.assertTrue(np.all(np.abs(action) <= 1))

    def test_aggregation_uses_episode_denominators(self):
        metrics = summarize([
            Episode(1, 10, 4, 1, False, True, False, False),
            Episode(2, 30, -2, 0.5, True, False, True, False),
        ])
        self.assertEqual(metrics["steps"], 40)
        self.assertEqual(metrics["collision_rate"], 0.5)
        self.assertEqual(metrics["success_rate"], 0.5)
        self.assertEqual(metrics["mean_route_completion"], 0.75)
        self.assertEqual(metrics["mean_reward"], 1)

    def test_idm_applied_actuators_differ_from_placeholder(self):
        env = make_env("validation", idm=True)
        self.addCleanup(env.close)
        obs, _ = env.reset(seed=1000)
        self.assertTrue(env.observation_space.contains(obs))
        placeholder = np.zeros(2, dtype=np.float32)
        _, _, _, _, info = env.step(placeholder)
        actual = applied_controls(info)
        np.testing.assert_allclose(actual, [env.agent.steering, env.agent.throttle_brake])
        np.testing.assert_allclose(actual, info["raw_action"])
        self.assertFalse(np.allclose(actual, placeholder))


if __name__ == "__main__":
    unittest.main()
