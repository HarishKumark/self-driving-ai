"""Experiment 006: replay frozen hybrid validation in order and retain failures only."""
import argparse
import csv
import json
from collections import deque
from dataclasses import asdict
from hashlib import file_digest
from pathlib import Path
from time import perf_counter

from src.evaluate import lane_state, run_episode
from src.scenarios import SEEDS, scenario_config

REFERENCE = Path("benchmarks/matched/validation/42-both.csv")
SHA = "77341de7e81ca49f4741cbfb60a6f409a8e87a703aab9062f36accf36e31a847"


def failures(rows):
    rows = list(rows)
    if [int(r["seed"]) for r in rows] != list(SEEDS["validation"]):
        raise ValueError("Expected exactly the ordered validation split")
    return [r for r in rows if r["collision"] == "True" or r["out_of_road"] == "True"
            or r["success"] != "True"]


class Recorder:
    def __init__(self, env, controller):
        self.env = env
        self.controller = controller
        self.window = deque(maxlen=10)
        self.action_space = env.action_space

    @property
    def agent(self):
        return self.env.agent

    def reset(self, *, seed):
        self.window.clear()
        self.step_number = 0
        self.seed = seed
        self.obs, info = self.env.reset(seed=seed)
        return self.obs, info

    def step(self, action):
        self.step_number += 1
        lateral, heading = lane_state(self.agent)
        row = dict(seed=self.seed, step=self.step_number, speed_mps=self.agent.speed,
                   gap_m=self.controller.speed_assist.forward_gap(self.obs),
                   lateral_m=lateral, heading_rad=heading,
                   requested_steer=action[0], requested_pedal=action[1])
        result = self.env.step(action)
        self.obs, _, _, _, info = result
        v = self.agent
        row.update(applied_steer=info["steering"], applied_pedal=info["acceleration"],
                   crash_types="+".join(sorted(k for k in info if k.startswith("crash_") and bool(info[k]))),
                   off_lane=not v.on_lane, yellow=v.on_yellow_continuous_line,
                   white=v.on_white_continuous_line, sidewalk=v.crash_sidewalk,
                   departure=info["out_of_road"], crash=info["crash"])
        self.window.append(row)
        return result


def main():
    from src.ppo import PPOController, dependency_versions
    from src.scenarios import make_env

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--checkpoint", type=Path, default=Path("results/matched/frozen/final.zip"))
    args = parser.parse_args()
    with args.checkpoint.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != SHA:
            raise ValueError("Expected the frozen BC-E checkpoint")
    with REFERENCE.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
        cases = failures(rows)
    args.output.mkdir(parents=True, exist_ok=False)
    start = perf_counter()
    controller = PPOController(args.checkpoint, lane_assist=True, speed_assist=True)
    env = make_env("validation")
    windows = []
    try:
        recorder = Recorder(env, controller)
        for case in rows:
            episode = run_episode(recorder, int(case["seed"]), controller, None)
            differences = [k for k, v in asdict(episode).items() if str(v) != case[k]]
            if differences:
                raise ValueError(f"Replay mismatch {episode.seed}: {differences} {episode}")
            if case in cases:
                windows.extend(recorder.window)
            print(episode.seed, episode.termination_reason, flush=True)
    finally:
        env.close()
    with (args.output / "windows.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=windows[0].keys())
        writer.writeheader()
        writer.writerows(windows)
    manifest = dict(checkpoint_sha256=SHA, lane_assist=True, speed_assist=True,
                    seeds=list(SEEDS["validation"]), failures=[int(r["seed"]) for r in cases], environment=scenario_config("validation"),
                    seconds=perf_counter()-start, dependencies=dependency_versions())
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
