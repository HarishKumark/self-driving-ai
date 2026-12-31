import unittest
from importlib.util import find_spec

HAS_PPO = find_spec("stable_baselines3") is not None
if HAS_PPO:
    from src.experiment004 import extra_penalty, load_data, torch, weights_for


@unittest.skipUnless(HAS_PPO, "requires the optional PPO environment")
class SteeringTests(unittest.TestCase):
    def test_group_mass_and_recovery_priority(self):
        target = torch.tensor([0., .01, .4, -.2, .6, 0., -.1])
        side = torch.tensor([0, 0, 0, 0, -1, -1, 1])
        weights = weights_for(target, side)
        torch.testing.assert_close(weights, torch.tensor([.2, .2, .2, .2, .05, .05, .1]))
        with self.assertRaises(ValueError):
            weights_for(target, side * 0)

    def test_direction_penalty_and_neutral_gradient(self):
        target = torch.tensor([.0, .3, -.3, .3, .3])
        pred = torch.tensor([.1, -.1, .1, .1, -.1], requires_grad=True)
        recovery = torch.tensor([False, True, True, True, False])
        errors = (pred - target).square()
        loss = extra_penalty(target, recovery, pred, errors)
        loss.backward()
        torch.testing.assert_close(pred.grad, torch.tensor([.04, -.16, .16, 0., 0.]))

    def test_source_excludes_validation_and_smoke_runs(self):
        for smoke in (True, False):
            with self.assertRaises(ValueError):
                load_data(None, {"experiment": "003", "smoke": smoke, "train": [1000]})
