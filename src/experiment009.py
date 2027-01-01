"""Experiment 009. Optional MetaDrive-only crossing brake ablations."""
import argparse
import csv
import json
import platform
import shutil
import subprocess
from dataclasses import asdict
from math import cos, sin, hypot, inf
from pathlib import Path
from time import perf_counter

import numpy as np

from src.evaluate import run_episode, summarize
from src.experiment008 import (DEVELOPMENT, SHA, Predictor, Trace, clusters,
                               config, conflict_time, digest)

MODES = ("steering", "predictive", "rotation", "association", "combined")
GATE = 2.5


def align(points, yaw):
    """Represent past offsets in current axes. Translation remains in relative velocity."""
    c, s = cos(yaw), sin(yaw)
    return [(c*x + s*y, c*y - s*x) for x, y in points]


def associate(previous, current, speed, unique):
    # Predict past location under a stationary-world hypothesis as in 008.
    candidates = sorted((hypot(px-x-.2*speed, py-y), i, j)
                        for i, (x, y) in enumerate(current)
                        for j, (px, py) in enumerate(previous))
    pairs = {}
    used = set()
    for distance, i, j in candidates:
        if i in pairs or (unique and (distance > GATE or j in used)):
            continue
        pairs[i] = j, distance
        used.add(j)
    return pairs


class CrossingBrake:
    def __init__(self, mode):
        self.mode = mode
        self.history = []
        self.hold = 0
        self.index = 0
        self.records = []

    def update(self, scan, speed, heading):
        current = clusters(scan)
        ttc = inf
        old = []
        yaw = 0.
        if len(self.history) == 2:
            old, past = self.history.pop(0)
            if self.mode in ("rotation", "combined"):
                yaw = heading - past
                old = align(old, yaw)
        pairs = associate(old, current, speed, self.mode in ("association", "combined"))
        for i, (x, y) in enumerate(current):
            j, residual = pairs.get(i, (-1, inf))
            vx = vy = np.nan
            overlap = inf
            if j >= 0:
                px, py = old[j]
                vx, vy = (x-px)/.2, (y-py)/.2
                if (x >= 2 and abs(y) >= 1.5 and abs(vx+speed) <= 10 and
                        2 <= abs(vy) <= 13 and y*vy < 0 and vx < -1):
                    overlap = conflict_time(x, y, vx, vy)
                    ttc = min(ttc, overlap)
            confidence = 1 / (1 + (residual/GATE)**2)
            self.records.append((self.index, i, j, x, y, vx, vy, residual, confidence, overlap))
        self.index += 1
        self.history.append((current, heading))
        if ttc <= 1.25 and speed > 2:
            self.hold = 4
        brake = self.hold > 0
        self.hold = max(0, self.hold-1)
        return ttc, brake


class Recorder(Trace):
    def __init__(self, env, base, variant):
        super().__init__(env, base, "predictive" if variant == "predictive" else "steering")
        self.variant = variant

    def reset(self, *, seed):
        self.headings = []
        self.sensor = CrossingBrake(self.variant)
        return super().reset(seed=seed)

    def act(self, vehicle, observation):
        heading = float(vehicle.heading_theta)
        self.headings.append(heading)
        action = super().act(vehicle, observation)
        estimate = self.sensor.update(self.scan, self.before[0], heading)
        if self.variant == "predictive":
            if estimate != self.warnings[-1]:
                raise ValueError("Shadow estimator disagrees with original 008")
        elif self.variant != "steering":
            self.warnings.append(estimate)
            if estimate[1]:
                action[1] = -1.
        return action

    def save(self, path):
        counts = super().save(path)
        motion = path.with_suffix(".motion.npz")
        records = np.asarray(self.sensor.records).reshape(-1, 10)
        np.savez(motion, heading=self.headings, associations=records)
        return dict(counts, motion_sha256=digest(motion),
                    mean_speed_mps=float(np.mean([r[4][0] for r in self.rows])),
                    active_steps=sum(int(b) for _, b in self.warnings))


def main():
    from src.ppo import PPOController, dependency_versions
    from metadrive import MetaDriveEnv

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("mode", choices=MODES)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--checkpoint", type=Path, default=Path("results/matched/frozen/final.zip"))
    args = parser.parse_args()
    if digest(args.checkpoint) != SHA:
        raise ValueError("Expected frozen BC-E")
    original = json.loads(Path("benchmarks/experiment008/predictive/manifest.json").read_text())
    git = shutil.which("git") or "C:/Program Files/Git/cmd/git.exe"
    manifest = dict(mode=args.mode, smoke=args.smoke, training_seed=42, checkpoint_sha256=SHA,
                    device="cpu", deterministic=True, lane_assist=True, speed_assist=True,
                    platform=platform.platform(), python=platform.python_version(),
                    environment=config(), dependencies=dependency_versions(),
                    sources={p.name: digest(p) for p in sorted(Path("src").glob("*.py"))},
                    git_head=subprocess.check_output([git, "rev-parse", "HEAD"], text=True).strip(),
                    rotation=args.mode in ("rotation", "combined"),
                    unique=args.mode in ("association", "combined"), gate_m=GATE)
    for k in ("platform", "python", "dependencies", "environment"):
        if original[k] != manifest[k]:
            raise ValueError(f"Unmatched {k}")
    folder = args.root / args.mode
    folder.mkdir(parents=True, exist_ok=False)
    base = PPOController(args.checkpoint, lane_assist=True, speed_assist=True)
    env = MetaDriveEnv(config())
    trace = Recorder(env, base, args.mode)
    start = perf_counter()
    episodes = []
    try:
        with (folder / "episodes.csv").open("w", newline="") as stream:
            for seed in DEVELOPMENT[:2] if args.smoke else DEVELOPMENT:
                ep = run_episode(trace, seed, trace, None)
                path = folder / f"{seed}.npz"
                row = dict(asdict(ep), **trace.save(path), trace_sha256=digest(path))
                if not episodes:
                    writer = csv.DictWriter(stream, fieldnames=row)
                    writer.writeheader()
                writer.writerow(row)
                stream.flush()
                episodes.append(ep)
                print(args.mode, seed, ep.termination_reason, flush=True)
    finally:
        env.close()
    seconds = perf_counter() - start
    summary = summarize(episodes)
    manifest.update(summary=summary, seconds=seconds, steps_per_second=summary["steps"]/seconds,
                    seeds=[ep.seed for ep in episodes], episodes_sha256=digest(folder / "episodes.csv"))
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")


if __name__ == "__main__":
    main()
