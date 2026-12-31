"""Experiment 008. Matched MetaDrive development runs only."""
import argparse
import csv
import json
import platform
import shutil
import subprocess
from dataclasses import asdict
from hashlib import sha256
from math import cos, sin
from pathlib import Path
from time import perf_counter

import numpy as np

from src.evaluate import applied_controls, lane_state, run_episode, summarize
from src.experiment006 import SHA
from src.experiment007 import COS, SIN, assist, preview
from src.scenarios import LIDAR_RANGE, LIDAR_RAYS, RESERVED_FINAL, SEEDS, scenario_config

DEVELOPMENT = range(1100, 1200)
MODES = ("frozen", "steering", "braking", "full", "predictive")


def config():
    for split in (*SEEDS.values(), RESERVED_FINAL):
        if set(DEVELOPMENT).intersection(split):
            raise ValueError("Overlapping development seeds")
    return dict(scenario_config("validation"), start_seed=DEVELOPMENT.start,
                num_scenarios=len(DEVELOPMENT))


def combine(mode, base, extra):
    result = base.copy()
    if mode in ("steering", "full", "predictive"):
        result[0] = extra[0]
    if mode in ("braking", "full"):
        result[1] = extra[1]
    return result


def conflict_time(x, y, vx, vy):
    """First overlap with an approximate combined vehicle box in a fixed ego frame."""
    enter, leave = 0., 2.
    for p, v, radius in ((x, vx, 4.6), (y, vy, 2.)):
        if abs(v) < 1e-6:
            if abs(p) > radius:
                return np.inf
        else:
            a, b = (-radius-p)/v, (radius-p)/v
            enter, leave = max(enter, min(a, b)), min(leave, max(a, b))
    return enter if enter <= leave else np.inf


def traffic(env, step):
    from metadrive.component.sensors.lidar import Lidar

    ego = env.agent
    c, s = cos(ego.heading_theta), sin(ego.heading_theta)
    objects = next(iter(env.observations.values())).detected_objects
    for other in Lidar.get_surrounding_vehicles(objects):
        if other is ego:
            continue
        dx, dy = other.position - ego.position
        du, dv = other.velocity - ego.velocity
        x, y = dx*c + dy*s, dy*c - dx*s
        vx, vy = du*c + dv*s, dv*c - du*s
        yield step, x, y, vx, vy, conflict_time(x, y, vx, vy)


def clusters(scan):
    """Group contiguous lidar returns in a forward sector, including both flanks."""
    idx = np.arange(-LIDAR_RAYS // 4, LIDAR_RAYS // 4 + 1)
    ranges = scan[idx] * LIDAR_RANGE
    hits = np.flatnonzero(ranges < 25.)
    if len(hits) < 2:
        return []
    breaks = (np.diff(hits) > 1) | (np.abs(np.diff(ranges[hits])) > 1.5)
    centers = []
    for group in np.split(hits, np.flatnonzero(breaks) + 1):
        if len(group) < 2:
            continue
        x = ranges[group] * COS[idx[group]]
        y = ranges[group] * SIN[idx[group]]
        centers.append(((x.min()+x.max())/2, (y.min()+y.max())/2))
    return centers


class Predictor:
    """Estimate crossing motion from scans two decisions (0.2 s) apart."""
    def __init__(self):
        self.history = []
        self.hold = 0

    def update(self, scan, speed):
        current = clusters(scan)
        ttc = np.inf
        if len(self.history) == 2:
            previous = self.history.pop(0)
            for x, y in current:
                if not previous or x < 2 or abs(y) < 1.5:
                    continue
                # Match near the expected location of a stationary obstacle.
                px, py = min(previous, key=lambda p: (p[0]-x-.2*speed)**2 + (p[1]-y)**2)
                vx, vy = (x-px)/.2, (y-py)/.2
                if (abs(vx+speed) <= 10 and 2 <= abs(vy) <= 13
                        and y*vy < 0 and vx < -1):
                    ttc = min(ttc, conflict_time(x, y, vx, vy))
        self.history.append(current)
        if ttc <= 1.25 and speed > 2:
            self.hold = 4
        brake = self.hold > 0
        self.hold = max(0, self.hold-1)
        return ttc, brake


class Trace:
    """Use the original evaluation loop and capture each transition once."""
    def __init__(self, env, base, mode):
        self.env, self.base, self.mode = env, base, mode
        self.action_space = env.action_space
        predict = base.model.predict

        def record(*args, **kwargs):
            action, state = predict(*args, **kwargs)
            self.neural = action.copy()
            return action, state

        base.model.predict = record

    @property
    def agent(self):
        return self.env.agent

    def reset(self, *, seed):
        self.rows, self.neighbors = [], []
        self.predictor = Predictor()
        self.warnings = []
        return self.env.reset(seed=seed)

    def act(self, vehicle, observation):
        base = self.base.act(vehicle, observation)
        extra, _, _ = assist(base, vehicle.speed, preview(vehicle), observation)
        self.base_action = base
        self.neighbors.extend(sorted(traffic(self.env, len(self.rows))))
        self.before = (vehicle.speed, *lane_state(vehicle))
        self.scan = observation[-LIDAR_RAYS:].copy()
        action = combine(self.mode, base, extra)
        if self.mode == "predictive":
            ttc, brake = self.predictor.update(self.scan, vehicle.speed)
            self.warnings.append((ttc, brake))
            if brake:
                action[1] = -1.
        return action

    def step(self, action):
        requested = action.copy()
        transition = self.env.step(action)
        info = transition[-1]
        self.rows.append((self.neural, self.base_action, requested, applied_controls(info),
                          self.before, self.scan, bool(info["crash"]), bool(info["crash_vehicle"]),
                          bool(info["out_of_road"]), bool(self.agent.on_lane), info["route_completion"]))
        return transition

    def save(self, path):
        keys = "neural assisted requested applied state lidar crash crash_vehicle out_of_road on_lane progress"
        data = dict(zip(keys.split(), map(np.asarray, zip(*self.rows)), strict=True))
        if self.warnings:
            data["lidar_ttc"], data["brake"] = map(np.asarray, zip(*self.warnings))
        np.savez(path, **data, traffic=np.asarray(self.neighbors).reshape(-1, 6))
        changed = data["requested"] != data["assisted"]
        return dict(base_steps=int(np.any(data["assisted"] != data["neural"], axis=1).sum()),
                    steering_steps=int(changed[:, 0].sum()), pedal_steps=int(changed[:, 1].sum()),
                    vehicle_crash=bool(data["crash_vehicle"].any()),
                    off_lane_steps=int((~data["on_lane"]).sum()))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def main():
    from src.ppo import PPOController, dependency_versions

    from metadrive import MetaDriveEnv
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("mode", choices=MODES)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--checkpoint", type=Path, default=Path("results/matched/frozen/final.zip"))
    args = parser.parse_args()
    if digest(args.checkpoint) != SHA:
        raise ValueError("Wrong frozen checkpoint")
    git = shutil.which("git") or "C:/Program Files/Git/cmd/git.exe"
    manifest = dict(mode=args.mode, smoke=args.smoke, environment=config(), dependencies=dependency_versions(),
                    python=platform.python_version(), platform=platform.platform(), checkpoint_sha256=SHA,
                    training_seed=42, device="cpu", deterministic=True, lane_assist=True, speed_assist=True,
                    git_head=subprocess.check_output([git, "rev-parse", "HEAD"], text=True).strip(),
                    sources={p.name: digest(p) for p in sorted(Path("src").glob("*.py"))})
    folder = args.output / args.mode
    folder.mkdir(parents=True, exist_ok=False)
    base = PPOController(args.checkpoint, lane_assist=True, speed_assist=True)
    env = MetaDriveEnv(config())
    trace = Trace(env, base, args.mode)
    episodes = []
    start = perf_counter()
    try:
        with (folder / "episodes.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            for seed in DEVELOPMENT[:2] if args.smoke else DEVELOPMENT:
                ep = run_episode(trace, seed, trace, None)
                path = folder / f"{seed}.npz"
                row = dict(asdict(ep), **trace.save(path), trace_sha256=digest(path))
                if not episodes:
                    writer.writerow(row.keys())
                writer.writerow(row.values())
                stream.flush()
                episodes.append(ep)
                print(args.mode, seed, ep.termination_reason, flush=True)
    finally:
        env.close()
    elapsed = perf_counter() - start
    summary = summarize(episodes)
    manifest.update(summary=summary, seconds=elapsed, steps_per_second=summary["steps"]/elapsed,
                    seeds=[e.seed for e in episodes], episodes_sha256=digest(folder / "episodes.csv"))
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
