import csv
import unittest
from types import SimpleNamespace

from src.experiment006 import Recorder, REFERENCE, failures


class Experiment006Tests(unittest.TestCase):
    def test_validation_only(self):
        with REFERENCE.open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        selected = failures(rows)
        self.assertEqual(len(selected), 10)
        self.assertEqual(sum(r["seed"] == "1013" for r in selected), 1)
        for seed in ("1001", "2000", "3000"):
            with self.assertRaises(ValueError):
                failures([dict(rows[0], seed=seed), *rows[1:]])

    def test_transition_alignment(self):
        lane = SimpleNamespace(local_coordinates=lambda p: (0, p), heading_theta_at=lambda d: 0)
        vehicle = SimpleNamespace(speed=9, position=0.2, lane=lane, heading_theta=0,
                                  on_lane=True, on_yellow_continuous_line=False,
                                  on_white_continuous_line=False, crash_sidewalk=False)

        def step(action):
            vehicle.speed = 5
            vehicle.position = 0.4
            vehicle.on_lane = False
            return 20, 0, True, False, dict(steering=0, acceleration=-1, crash_vehicle=True,
                                            crash=True, out_of_road=True)

        env = SimpleNamespace(action_space=None, agent=vehicle, reset=lambda seed: (12, {}), step=step)
        controller = SimpleNamespace(speed_assist=SimpleNamespace(forward_gap=lambda obs: obs))
        recorder = Recorder(env, controller)
        recorder.reset(seed=1000)
        recorder.step([0, -0.8])
        row = recorder.window[0]
        self.assertEqual((row["speed_mps"], row["gap_m"], row["lateral_m"]), (9, 12, 0.2))
        self.assertEqual((row["requested_pedal"], row["applied_pedal"]), (-0.8, -1))
        self.assertTrue(row["off_lane"])
        self.assertEqual(row["crash_types"], "crash_vehicle")
        recorder.reset(seed=1001)
        self.assertFalse(recorder.window)
