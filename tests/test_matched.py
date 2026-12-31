import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from benchmarks.matched.verify import audit, paired


class MatchedBenchmarkTests(unittest.TestCase):
    def test_paired_uses_only_discordant_pairs_for_exact_test(self):
        hybrid = [{"clean": True}] * 4
        baseline = [{"clean": False}] * 3 + [{"clean": True}]
        stats = paired(hybrid, baseline, "clean")
        self.assertEqual(stats["both"], 1)
        self.assertEqual(stats["hybrid_only"], 3)
        self.assertEqual(stats["exact_mcnemar_two_sided"], .25)
        self.assertEqual(paired(hybrid, hybrid, "clean")["exact_mcnemar_two_sided"], 1)

    def test_duplicate_seed_rejected(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "episodes.csv"
            path.write_text("seed\n1\n1\n")
            with self.assertRaisesRegex(ValueError, "seeds"):
                audit(path, {"seeds": [1, 2]}, [1, 2])

    def test_arrival_with_collision_is_not_clean(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "episodes.csv"
            with path.open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow("seed steps success collision out_of_road horizon_reached reward route_completion".split())
                writer.writerow([1, 4, True, True, False, False, 2, 1])
            report = dict(seeds=[1], episodes=1, steps=4, horizon_episodes=0, out_of_road_episodes=0,
                          success_rate=1, clean_arrival_rate=0, collision_rate=1, road_departure_rate=0,
                          mean_route_completion=1, mean_reward=2, steps_per_second=2, evaluation_duration_seconds=2)
            self.assertFalse(audit(path, report, [1])[0]["clean"])
            report["clean_arrival_rate"] = 1
            with self.assertRaisesRegex(ValueError, "clean_arrival_rate"):
                audit(path, report, [1])
