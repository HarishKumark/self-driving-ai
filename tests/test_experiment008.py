import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from benchmarks.experiment008.verify import compare
from src.experiment008 import DEVELOPMENT, Predictor, Trace, clusters, combine, config, conflict_time
from src.scenarios import RESERVED_FINAL, SEEDS, scenario_config


class Experiment008Tests(unittest.TestCase):
    def test_development_is_disjoint_and_preserves_simulation(self):
        self.assertEqual(DEVELOPMENT, range(1100, 1200))
        for split in (*SEEDS.values(), RESERVED_FINAL):
            self.assertTrue(set(DEVELOPMENT).isdisjoint(split))
        self.assertEqual(config(), dict(scenario_config("validation"), start_seed=1100, num_scenarios=100))
        with patch.dict(SEEDS, {"future": range(1199, 1201)}):
            with self.assertRaises(ValueError):
                config()

    def test_factorial_controls_without_mutation(self):
        base = np.array([.1, .2])
        extra = np.array([.3, -.4])
        for mode, expected in [("frozen", base), ("steering", [.3, .2]),
                               ("braking", [.1, -.4]), ("full", extra)]:
            action = combine(mode, base, extra)
            np.testing.assert_array_equal(action, expected)
            action[:] = 0
        np.testing.assert_array_equal(base, [.1, .2])
        np.testing.assert_array_equal(extra, [.3, -.4])

    def test_overlap_requires_both_axes_at_same_time(self):
        self.assertAlmostEqual(conflict_time(9.6, 0, -5, 0), 1)
        self.assertEqual(conflict_time(0, 0, 0, 0), 0)
        self.assertEqual(conflict_time(6, -6, -3, 4), 1)
        for case in [(6, 0, 1, 0), (6, 3, -3, 0), (8, 6, -10, -2), (20, 0, -5, 0)]:
            self.assertTrue(np.isinf(conflict_time(*case)))

    def test_diagnostics_are_separate_from_policy_and_post_step_flags(self):
        obs = np.ones(259)
        model = SimpleNamespace(predict=lambda x: (np.array([.2, .4]), None))
        def act(vehicle, x):
            self.assertIs(x, obs)
            action, _ = model.predict(x)
            action[0] = .3
            return action
        vehicle = SimpleNamespace(speed=4, on_lane=False)
        info = dict(steering=.1, acceleration=-.5, crash=True, crash_vehicle=True,
                    out_of_road=False, route_completion=.1)
        env = SimpleNamespace(agent=vehicle, action_space=None, reset=lambda seed: (obs, {}),
                              step=lambda a: (obs, 0, True, False, info))
        trace = Trace(env, SimpleNamespace(model=model, act=act), "frozen")
        trace.reset(seed=1100)
        with patch("src.experiment008.preview", return_value=(0, 0, 0)), \
                patch("src.experiment008.lane_state", return_value=(0, 0)), \
                patch("src.experiment008.traffic", return_value=[(0, 2, 0, 0, 0, 0)]):
            trace.step(trace.act(vehicle, obs))
        row = trace.rows[0]
        np.testing.assert_array_equal(row[0], [.2, .4])
        np.testing.assert_array_equal(row[2], [.3, .4])
        np.testing.assert_allclose(row[3], [.1, -.5])
        self.assertEqual(row[6:10], (True, True, False, False))
        trace.reset(seed=1101)
        self.assertEqual((trace.rows, trace.neighbors), ([], []))

    def test_paired_comparison_counts_new_crash_on_previous_failure(self):
        old = [dict(seed=i, clean=i == 1, collision=False) for i in range(3)]
        new = [dict(seed=i, clean=i == 0, collision=i != 0) for i in range(3)]
        self.assertEqual(compare(old, new), dict(recovered=[0], regressions=[1], new_collisions=[1, 2]))

    def test_lidar_wrap_and_isolated_return(self):
        scan = np.ones(240)
        scan[[239, 0, 1, 20]] = .2
        centers = clusters(scan)
        self.assertEqual(len(centers), 1)
        np.testing.assert_allclose(centers[0], [10, 0], atol=.01)

    def test_crossing_both_sides_and_hold_expiry(self):
        for side in (-1, 1):
            predictor = Predictor()
            frames = [[(10, 7*side)], [], [(8, 6*side)], [], [], [], []]
            with patch("src.experiment008.clusters", side_effect=frames):
                values = [predictor.update(None, 10) for _ in frames]
            self.assertAlmostEqual(values[2][0], .8)
            self.assertEqual([b for _, b in values], [False, False, True, True, True, True, False])

    def test_parallel_receding_rear_and_low_speed(self):
        for point, speed in [((8, 7), 10), ((8, 8), 10), ((-1, 6), 10), ((8, 6), 1)]:
            predictor = Predictor()
            with patch("src.experiment008.clusters", side_effect=[[(10, 7)], [], [point]]):
                self.assertFalse(any(predictor.update(None, speed)[1] for _ in range(3)))

    def test_archived_benchmark_and_checkpoint_guard(self):
        import io
        import json
        from contextlib import redirect_stdout
        from benchmarks.experiment008.verify import INITIAL, ROOT, check_manifest, verify

        manifest = json.loads((ROOT / "frozen" / "manifest.json").read_text())
        with self.assertRaisesRegex(ValueError, "checkpoint"):
            check_manifest(dict(manifest, checkpoint_sha256="wrong"), "frozen", manifest)
        with redirect_stdout(io.StringIO()):
            results = verify(ROOT, (*INITIAL, "predictive"))
        self.assertEqual(len(results["predictive"]), 100)
