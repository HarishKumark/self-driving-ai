import argparse
import csv
import json
import logging
import platform
from dataclasses import asdict, dataclass
from importlib.metadata import version
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np

from src.controller import ControllerSettings, LaneController
from src.scenarios import SEEDS, make_env, scenario_config


@dataclass
class Episode:
    seed: int
    steps: int
    reward: float
    route_completion: float
    collision: bool
    success: bool
    out_of_road: bool
    horizon_reached: bool


def applied_controls(info):
    controls = np.asarray([info["steering"], info["acceleration"]], dtype=np.float32)
    if not np.all(np.isfinite(controls) & (np.abs(controls) <= 1)):
        raise ValueError(f"Invalid simulator actuator values: {controls}")
    return controls


def run_episode(env, seed, controller, telemetry_path):
    observation, _ = env.reset(seed=seed)
    neutral_action = np.zeros(env.action_space.shape, dtype=env.action_space.dtype)
    observations = [observation.copy()]
    controls, rewards, progress, collisions, speeds = [], [], [], [], []
    terminated = truncated = False
    while not (terminated or truncated):
        action = neutral_action if controller is None else controller.act(env.agent, observation)
        observation, reward, terminated, truncated, info = env.step(action)
        observations.append(observation.copy())
        controls.append(applied_controls(info))
        rewards.append(reward)
        progress.append(info["route_completion"])
        collisions.append(info["crash"])
        speeds.append(info["velocity"])
    if telemetry_path is not None:
        np.savez_compressed(
            telemetry_path, observations=np.asarray(observations, dtype=np.float32),
            applied_controls=np.asarray(controls), rewards=np.asarray(rewards),
            route_completion=np.asarray(progress), collision=np.asarray(collisions),
            speed_mps=np.asarray(speeds),
        )
    return Episode(
        seed, len(rewards), sum(rewards), float(progress[-1]), any(collisions),
        bool(info["arrive_dest"]), bool(info["out_of_road"]), bool(info["max_step"]),
    )


def summarize(episodes):
    return {
        "episodes": len(episodes),
        "steps": sum(episode.steps for episode in episodes),
        "collision_rate": mean(episode.collision for episode in episodes),
        "mean_route_completion": mean(episode.route_completion for episode in episodes),
        "mean_reward": mean(episode.reward for episode in episodes),
        "success_rate": mean(episode.success for episode in episodes),
        "out_of_road_episodes": sum(episode.out_of_road for episode in episodes),
        "horizon_episodes": sum(episode.horizon_reached for episode in episodes),
    }


def evaluate(policy, args):
    seeds = list(SEEDS[args.split][:args.limit])
    output = args.output / policy
    output.mkdir(parents=True, exist_ok=False)
    telemetry = None
    if args.telemetry:
        telemetry = args.telemetry / policy
        telemetry.mkdir(parents=True, exist_ok=False)

    settings = ControllerSettings()
    controller = None if policy == "idm" else LaneController(settings)
    env = make_env(args.split, idm=controller is None)
    observation_space = env.observation_space
    started = perf_counter()
    episodes = []
    try:
        with (output / "episodes.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=Episode.__dataclass_fields__)
            writer.writeheader()
            for seed in seeds:
                path = None if telemetry is None else telemetry / f"{seed}.npz"
                episode = run_episode(env, seed, controller, path)
                episodes.append(episode)
                writer.writerow(asdict(episode))
                stream.flush()
                logging.info(
                    "%s seed=%d steps=%d reward=%.2f completion=%.3f collision=%s success=%s",
                    policy, seed, episode.steps, episode.reward, episode.route_completion,
                    episode.collision, episode.success,
                )
    finally:
        env.close()

    report = {
        "policy": policy,
        "split": args.split,
        "seeds": seeds,
        "environment": scenario_config(args.split),
        "controller": "MetaDrive IDMPolicy defaults" if controller is None else asdict(settings),
        "observation": {"shape": observation_space.shape, "dtype": str(observation_space.dtype)},
        "action": {"shape": [2], "low": -1, "high": 1, "order": ["steering", "throttle_brake"]},
        "platform": platform.platform(),
        "python": platform.python_version(),
        "dependencies": {
            name: version(name) for name in ("metadrive-simulator", "numpy", "gymnasium", "panda3d")
        },
        "evaluation_duration_seconds": perf_counter() - started,
        **summarize(episodes),
    }
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description="Evaluate driving controllers on fixed MetaDrive seeds.")
    parser.add_argument("--policy", choices=("idm", "independent", "both"), default="both")
    parser.add_argument("--split", choices=SEEDS, default="test")
    parser.add_argument("--limit", type=int, help="Evaluate only the first N seeds in the split.")
    parser.add_argument("--output", type=Path, required=True, help="Directory for episode CSV and summary JSON.")
    parser.add_argument("--telemetry", type=Path, help="Directory for compressed per-episode telemetry.")
    args = parser.parse_args()
    if args.limit is not None and not 1 <= args.limit <= len(SEEDS[args.split]):
        parser.error(f"--limit must be between 1 and {len(SEEDS[args.split])} for this split")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    policies = ("idm", "independent") if args.policy == "both" else (args.policy,)
    for policy in policies:
        report = evaluate(policy, args)
        logging.info("%s completed %d episodes in %.1f seconds", policy, report["episodes"],
                     report["evaluation_duration_seconds"])


if __name__ == "__main__":
    main()
