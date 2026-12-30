import unittest
from importlib.util import find_spec

import gymnasium as gym

from src.scenarios import SEEDS


HAS_PPO = find_spec("stable_baselines3") is not None
if HAS_PPO:
    # Test discovery must load PyTorch before another test starts Panda3D on Windows.
    from src.train import TrainingScenarios


@unittest.skipUnless(HAS_PPO, "requires the optional PPO environment")
class TrainingScenarioTests(unittest.TestCase):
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
