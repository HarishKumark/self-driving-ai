import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from src.evaluate import Episode, run_episode, summarize
from src.scenarios import RESERVED_FINAL, SEEDS
from src.select_checkpoint import rank_key

HAS_PPO = find_spec("stable_baselines3") is not None
if HAS_PPO:
    from src.imitate import expert_examples, recovered, validate_trace
    from src.ppo import PPOController, mask_previous_controls


class DiagnosticsTests(unittest.TestCase):
    def test_reserved_ranges(self):
        self.assertEqual(SEEDS["validation"], range(1000, 1050))
        self.assertEqual(SEEDS["test"], range(2000, 2050))
        self.assertEqual(RESERVED_FINAL, range(3000, 3100))
        for seeds in SEEDS.values():
            self.assertTrue(set(RESERVED_FINAL).isdisjoint(seeds))

    def test_rank_progress_before_collision_avoidance(self):
        early = summarize([Episode(1000, 5, 5, .02, False, False, True, False)])
        late = summarize([Episode(1000, 80, 1, .8, True, False, False, False)])
        clean = summarize([Episode(1000, 90, 1, .99, False, True, False, False)])
        self.assertGreater(rank_key(late), rank_key(early))
        self.assertGreater(rank_key(clean), rank_key(late))
        self.assertEqual(early["road_departure_rate"], 1)
        self.assertEqual(clean["clean_arrival_rate"], 1)

    def test_transition_diagnostics(self):
        env = Mock()
        env.action_space = SimpleNamespace(shape=(2,), dtype=np.float32)
        env.agent.lane.local_coordinates.return_value = (1, .25)
        env.agent.lane.heading_theta_at.return_value = .1
        env.agent.heading_theta = .3
        env.reset.return_value = (np.zeros(259), {})
        info = dict(steering=.3, acceleration=.4, velocity=4, route_completion=.2,
                    crash=False, arrive_dest=False, out_of_road=True, max_step=False)
        env.step.return_value = (np.ones(259), 1, True, False, info)
        controller = Mock()
        controller.act.return_value = np.array([.2, .4])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trace.npz"
            run_episode(env, 1000, controller, path)
            with np.load(path) as data:
                self.assertEqual(data["observations"].shape, (2, 259))
                np.testing.assert_allclose(data["requested_controls"], [[.2, .4]])
                np.testing.assert_allclose(data["applied_controls"], [[.3, .4]])
                np.testing.assert_allclose(data["heading_error_rad"], [.2, .2])
                self.assertEqual(data["termination_reason"].item(), "out_of_road")


@unittest.skipUnless(HAS_PPO, "requires optional PPO environment")
class CloningTests(unittest.TestCase):
    def test_relabelled_trace_rejected(self):
        trace = dict(observations=np.full((12, 259), .5), applied_controls=np.zeros((11, 2)),
                     seed=np.array(1000), lateral_m=np.zeros(12), heading_error_rad=np.zeros(12))
        with self.assertRaisesRegex(ValueError, "Seed or spawn"):
            validate_trace(trace, 11, 0, 0.0)
        trace["seed"] = np.array(0)
        with self.assertRaisesRegex(ValueError, "Seed or spawn"):
            validate_trace(trace, 11, 0, -0.5)

    def test_reject_non_training_seeds(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            folder = root / "results/idm"
            folder.mkdir(parents=True)
            for seed in (1000, 1049, 2000, 3000):
                (folder / "episodes.csv").write_text(f"seed\n{seed}\n")
                with self.assertRaisesRegex(ValueError, "training seeds"):
                    expert_examples(root)

    def test_recovery_requires_sustained_alignment(self):
        lateral = np.full(61, .5)
        heading = np.zeros(61)
        lateral[1:10] = 0
        self.assertFalse(recovered(lateral, heading))
        lateral[10] = 0
        self.assertTrue(recovered(lateral, heading))
        self.assertFalse(recovered(lateral, heading + .2))

    def test_action_alignment(self):
        observations = np.full((3, 259), .5)
        actions = np.array([[.2, .1], [0, .7]])
        observations[1:, 5:7] = (actions + 1) / 2
        trace = dict(observations=observations, applied_controls=actions)
        inputs, targets = validate_trace(trace, 2, 0, None)
        np.testing.assert_array_equal(inputs, observations[:-1])
        np.testing.assert_array_equal(targets, actions)
        trace["applied_controls"] = actions[::-1]
        with self.assertRaisesRegex(ValueError, "Misaligned"):
            validate_trace(trace, 2, 0, None)

    def test_batch_and_inference_mask_agree(self):
        controller = PPOController.__new__(PPOController)
        controller.model = Mock()
        controller.model.predict.return_value = (np.zeros(2), None)
        controller.masks_previous_controls = True
        observations = np.zeros((3, 259))
        controller.act(None, observations[0])
        actual = controller.model.predict.call_args.args[0]
        np.testing.assert_array_equal(actual, mask_previous_controls(observations)[0])
        np.testing.assert_array_equal(np.flatnonzero(actual), [5, 6])
        self.assertFalse(observations.any())
