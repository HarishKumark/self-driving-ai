"""Experiment 007. Validation-only preview and close-range traffic assistance."""
import argparse
import csv
import json
from dataclasses import asdict
from hashlib import file_digest
from math import atan, hypot, pi
from pathlib import Path
from time import perf_counter

import numpy as np

from src.evaluate import run_episode, summarize
from src.experiment006 import REFERENCE, SHA, failures
from src.scenarios import LIDAR_RANGE, LIDAR_RAYS, SEEDS, make_env, scenario_config

ANGLES = np.arange(LIDAR_RAYS) * (2 * pi / LIDAR_RAYS)
COS, SIN = np.cos(ANGLES), np.sin(ANGLES)


def preview(vehicle):
    lane = vehicle.lane
    s, lateral = lane.local_coordinates(vehicle.position)
    heading = lane.heading_theta_at(s)
    error = (heading - vehicle.heading_theta + pi) % (2 * pi) - pi
    distance = max(3., vehicle.speed * .6)
    target = s + distance
    if target > lane.length and vehicle.navigation.next_ref_lanes:
        end = lane.position(lane.length, 0)
        target -= lane.length
        lane = min(vehicle.navigation.next_ref_lanes, key=lambda l: hypot(*(l.position(0, 0) - end)))
    future = lane.heading_theta_at(min(target, lane.length))
    curvature = ((future - heading + pi) % (2 * pi) - pi) / distance
    return lateral, error, curvature


def assist(action, speed, state, observation):
    lateral, error, curvature = state
    # Approximate bicycle model, positive steering turns left.
    steer = atan(2.7 * curvature) / .7 + .36 * lateral + 1.85 * error
    result = action.copy()
    result[0] = np.clip(.35 * action[0] + .65 * steer, -1, 1)
    ranges = observation[-LIDAR_RAYS:] * LIDAR_RANGE
    x, y = ranges * COS, ranges * SIN
    # Project the lane centre into ego coordinates over the near field.
    centre = lateral + x * error + .5 * curvature * x**2
    conflict = (x > 1.) & (x < 8.) & (np.abs(y - centre) < 1.25)
    flank = (np.abs(x) < 2.5) & (np.abs(y) < 1.45)
    gap = float(np.min(x[conflict], initial=LIDAR_RANGE))
    limit = (max(4., (3. / max(abs(curvature), .001)) ** .5) - speed) * .5
    if gap < 2.7 + .1 * speed + speed**2 / 12:
        limit = -1.
    elif flank.any() and speed > 4:
        limit = min(limit, -.3)
    result[1] = min(action[1], max(-1., limit))
    return result, gap, bool(flank.any())


class PreviewController:
    def __init__(self, base):
        self.base = base
        self.events = []

    def act(self, vehicle, observation):
        action = self.base.act(vehicle, observation)
        result, gap, flank = assist(action, vehicle.speed, preview(vehicle), observation)
        self.events.append((gap, flank, result[1] < action[1]))
        return result


def main():
    from src.ppo import PPOController, dependency_versions

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--checkpoint", type=Path, default=Path("results/matched/frozen/final.zip"))
    args = parser.parse_args()
    with args.checkpoint.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != SHA:
            raise ValueError("Expected the frozen BC-E checkpoint")
    with REFERENCE.open(newline="") as stream:
        baseline = list(csv.DictReader(stream))
    old = {int(r["seed"]) for r in failures(baseline)}
    args.output.mkdir(parents=True, exist_ok=False)
    controller = PreviewController(PPOController(args.checkpoint, lane_assist=True, speed_assist=True))
    env = make_env("validation")
    start = perf_counter()
    episodes = []
    try:
        with (args.output / "episodes.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            for seed in SEEDS["validation"]:
                controller.events.clear()
                episode = run_episode(env, seed, controller, None)
                row = asdict(episode)
                gaps, flanks, limited = zip(*controller.events)
                row.update(min_gap_m=min(gaps), flank_steps=sum(flanks), limited_steps=sum(limited),
                           last_gap_m=gaps[-1], last_flank=flanks[-1])
                if not episodes:
                    writer.writerow(row.keys())
                writer.writerow(row.values())
                stream.flush()
                episodes.append(episode)
                print(seed, episode.termination_reason, flush=True)
    finally:
        env.close()
    elapsed = perf_counter() - start
    new = {e.seed for e in episodes if not e.success or e.collision or e.out_of_road}
    report = summarize(episodes)
    report.update(recovered=sorted(old-new), regressions=sorted(new-old),
                  checkpoint_sha256=SHA, dependencies=dependency_versions(),
                  environment=scenario_config("validation"), seconds=elapsed,
                  steps_per_second=report["steps"]/elapsed, lane_assist=True, speed_assist=True,
                  source_sha256=__import__("hashlib").sha256(Path(__file__).read_bytes()).hexdigest())
    (args.output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
