import unittest
from math import pi
from unittest.mock import patch

import numpy as np

from src.experiment008 import Predictor
from src.experiment009 import (CrossingBrake, DEVELOPMENT, Recorder, align,
                               associate, config)
from src.scenarios import RESERVED_FINAL, SEEDS


class RobustBrakeTests(unittest.TestCase):
    def test_stationary_target_during_either_turn(self):
        for yaw in (-.12, .12):
            # Fixed object at world (10, 5), ego moved 1.6 m along its new x axis.
            old = [(10., 5.)]
            x = 10*np.cos(yaw) + 5*np.sin(yaw)
            y = -10*np.sin(yaw) + 5*np.cos(yaw)
            tracker = CrossingBrake("rotation")
            with patch("src.experiment009.clusters", side_effect=[old, [], [(x-1.6, y)]]):
                for angle in (0, yaw/2, yaw):
                    self.assertFalse(tracker.update(None, 8., angle)[1])
            np.testing.assert_allclose(tracker.records[-1][5:7], [-8., 0.], atol=1e-10)
            np.testing.assert_allclose(align(old, yaw-2*pi), [[x,y]])

    def test_crossing_receding_and_hold(self):
        for mode in ("rotation", "association", "combined"):
            for side in (-1, 1):
                for lateral, expected in ((6, True), (8, False)):
                    frames = [[(10, side*7)], [], [(8, side*lateral)], [], [], [], []]
                    t = CrossingBrake(mode)
                    with patch("src.experiment009.clusters", side_effect=frames):
                        flags = [t.update(None, 10, 0.)[1] for _ in frames]
                    self.assertEqual(flags, [False, False]+[expected]*4+[False])

    def test_nearest_unique_and_gated(self):
        prior = [(10, 3), (10, 4)]
        now = [(8, 3.1), (8, 3.2), (8, -5)]
        self.assertEqual([v[0] for v in associate(prior, now, 10, False).values()], [0,0,0])
        matches = associate(prior, now, 10, True)
        self.assertEqual({i:v[0] for i,v in matches.items()}, {0:0, 1:1})
        self.assertEqual(associate([], now, 10, True), {})

    def test_occlusion_and_reset(self):
        t = CrossingBrake("association")
        with patch("src.experiment009.clusters", side_effect=[[(10, 7)], [], [], [(8, 6)]]):
            for _ in range(4):
                self.assertFalse(t.update(None, 10, 0)[1])
        self.assertEqual(t.records[-1][2], -1)
        self.assertEqual(t.records[-1][8], 0)
        from unittest.mock import Mock
        trace = Recorder(Mock(), Mock(), "rotation")
        trace.reset(seed=1100)
        trace.sensor = t
        trace.sensor.hold = 3
        trace.headings.append(.2)
        trace.reset(seed=1101)
        self.assertEqual((trace.sensor.history, trace.sensor.records, trace.headings), ([],[],[]))
        self.assertEqual(trace.sensor.hold, 0)

    def test_shadow_matches_original_and_replays(self):
        frames = [[(10, 7)], [], [(8, 6)], [], [], [], []]
        baseline = Predictor()
        with patch("src.experiment008.clusters", side_effect=frames):
            original = [baseline.update(None, 10) for _ in frames]
        for _ in range(2):
            replay = CrossingBrake("predictive")
            with patch("src.experiment009.clusters", side_effect=frames):
                self.assertEqual([replay.update(None, 10, .3) for _ in frames], original)

    def test_development_only(self):
        self.assertEqual(DEVELOPMENT, range(1100,1200))
        for split in (*SEEDS.values(), RESERVED_FINAL):
            self.assertTrue(set(DEVELOPMENT).isdisjoint(split))
        self.assertAlmostEqual(config()["physics_world_step_size"]*config()["decision_repeat"], .1)

    def test_integrated_telemetry_replay(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from types import SimpleNamespace
        from benchmarks.experiment009.verify import replay
        from src.experiment009 import digest

        env = SimpleNamespace(action_space=None, reset=lambda seed: (None, {}))
        model = SimpleNamespace(predict=lambda x: (np.array([0., .4]), None))
        base = SimpleNamespace(model=model, act=lambda v, x: model.predict(x)[0])
        vehicle = SimpleNamespace(speed=8., heading_theta=.25, on_lane=True)
        env.agent = vehicle
        env.step = lambda action: (None, 0, True, False, dict(
            steering=action[0], acceleration=action[1], crash=False,
            crash_vehicle=False, out_of_road=False, route_completion=.5))
        trace = Recorder(env, base, "rotation")
        trace.reset(seed=1100)
        with patch("src.experiment008.traffic", return_value=[]), \
                patch("src.experiment008.preview", return_value=(0,0,0)), \
                patch("src.experiment008.lane_state", return_value=(0,0)):
            for i in range(4):
                scan = np.ones(259)
                scan[-230:-227] = .2
                vehicle.heading_theta += .02
                trace.step(trace.act(vehicle, scan))
        with TemporaryDirectory() as directory:
            folder = Path(directory)/"rotation"
            folder.mkdir()
            path = folder/"1100.npz"
            row = dict(trace.save(path), seed="1100", steps=4, route_completion=.5,
                       collision=False, out_of_road=False, trace_sha256=digest(path))
            row["vehicle_crash"] = str(row["vehicle_crash"])
            replay(folder, row)
            with self.assertRaisesRegex(ValueError, "motion hash"):
                replay(folder, dict(row, motion_sha256="invalid"))

    def test_predeclared_combination_gate(self):
        from benchmarks.experiment009.verify import supports_combination
        base = dict(clean_arrival_rate=.83, collision_rate=.16, road_departure_rate=.01)
        better = dict(base, clean_arrival_rate=.84)
        result = dict(predictive=base, rotation=better, association=base)
        self.assertFalse(supports_combination(result))
        result["association"] = better
        self.assertTrue(supports_combination(result))
        result["rotation"] = dict(better, road_departure_rate=.02)
        self.assertFalse(supports_combination(result))

    def test_published_comparison(self):
        import io
        import json
        from contextlib import redirect_stdout
        from benchmarks.experiment009.verify import ROOT, verify

        with redirect_stdout(io.StringIO()):
            report = verify(ROOT)
        self.assertEqual(report, json.loads((ROOT/"comparison.json").read_text()))
        self.assertFalse(report["combination_supported"])
        self.assertFalse(any(r["targets_met"] for r in report["results"].values()))
