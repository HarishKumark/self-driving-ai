import argparse
import csv
import json
import logging
import platform
from dataclasses import asdict, dataclass
from hashlib import file_digest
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
    termination_reason: str = ""
    mean_abs_lateral_m: float = 0.0
    max_abs_lateral_m: float = 0.0


def lane_state(vehicle):
    lane = vehicle.lane
    distance, lateral = lane.local_coordinates(vehicle.position)
    angle = vehicle.heading_theta - lane.heading_theta_at(distance)
    return lateral, (angle + np.pi) % (2 * np.pi) - np.pi


def applied_controls(info):
    controls = np.asarray([info["steering"], info["acceleration"]], dtype=np.float32)
    if not np.all(np.isfinite(controls) & (np.abs(controls) <= 1)):
        raise ValueError(f"Invalid simulator actuator values: {controls}")
    return controls


def run_episode(env, seed, controller, telemetry_path, *, screenshot=None):
    observation, _ = env.reset(seed=seed)
    neutral_action = np.zeros(env.action_space.shape, dtype=env.action_space.dtype)
    observations = [observation.copy()]
    controls, rewards, progress, collisions, speeds = [], [], [], [], []
    requested, geometry = [], []
    if telemetry_path is not None:
        geometry.append(lane_state(env.agent))
    departed = False
    offsets = []
    terminated = truncated = False
    while not (terminated or truncated):
        action = neutral_action if controller is None else controller.act(env.agent, observation)
        observation, reward, terminated, truncated, info = env.step(action)
        departed |= bool(info["out_of_road"])
        state = lane_state(env.agent)
        offsets.append(abs(float(state[0])))
        if telemetry_path is not None:
            requested.append(info["raw_action"] if controller is None else action.copy())
            geometry.append(state)
        observations.append(observation.copy())
        controls.append(applied_controls(info))
        rewards.append(reward)
        progress.append(info["route_completion"])
        collisions.append(info["crash"])
        speeds.append(info["velocity"])
        if screenshot is not None and (len(rewards) == 40 or terminated or truncated):
            from panda3d.core import Filename

            if not screenshot.exists():
                filename = Filename.fromOsSpecific(str(screenshot.resolve()))
                if not env.engine.win.saveScreenshot(filename):
                    raise RuntimeError(f"Could not save 3D frame to {screenshot}")
    reasons = [key for key in ("arrive_dest", "out_of_road", "crash", "max_step") if info[key]]
    reason = "+".join(reasons) or ("truncated" if truncated else "terminated")
    if telemetry_path is not None:
        lateral, heading = np.asarray(geometry).T
        np.savez_compressed(
            telemetry_path, seed=seed, requested_controls=np.asarray(requested),
            lateral_m=lateral, heading_error_rad=heading, termination_reason=reason,
            terminated=terminated, truncated=truncated,
            observations=np.asarray(observations, dtype=np.float32),
            applied_controls=np.asarray(controls), rewards=np.asarray(rewards),
            route_completion=np.asarray(progress), collision=np.asarray(collisions),
            speed_mps=np.asarray(speeds),
        )
    return Episode(
        seed, len(rewards), sum(rewards), float(progress[-1]), any(collisions),
        bool(info["arrive_dest"]), departed, bool(info["max_step"]), reason,
        mean(offsets), max(offsets),
    )


def summarize(episodes):
    return {
        "episodes": len(episodes),
        "steps": sum(episode.steps for episode in episodes),
        "collision_rate": mean(episode.collision for episode in episodes),
        "mean_route_completion": mean(episode.route_completion for episode in episodes),
        "mean_reward": mean(episode.reward for episode in episodes),
        "mean_abs_lateral_m": mean(e.mean_abs_lateral_m for e in episodes),
        "success_rate": mean(episode.success for episode in episodes),
        "clean_arrival_rate": mean(e.success and not e.collision and not e.out_of_road for e in episodes),
        "road_departure_rate": mean(e.out_of_road for e in episodes),
        "out_of_road_episodes": sum(episode.out_of_road for episode in episodes),
        "horizon_episodes": sum(episode.horizon_reached for episode in episodes),
    }


def evaluate(policy, args):
    seeds = [args.seed] if args.seed is not None else list(SEEDS[args.split][:args.limit])
    output = args.output / policy
    output.mkdir(parents=True, exist_ok=False)
    telemetry = None
    if args.telemetry:
        telemetry = args.telemetry / policy
        telemetry.mkdir(parents=True, exist_ok=False)

    settings = ControllerSettings()
    controller = None if policy == "idm" else LaneController(settings)
    dependencies = {name: version(name) for name in ("metadrive-simulator", "numpy", "gymnasium", "panda3d")}
    controller_info = "MetaDrive IDMPolicy defaults" if controller is None else asdict(settings)
    if policy == "ppo":
        from src.ppo import PPOController, dependency_versions

        controller = PPOController(args.checkpoint, lane_assist=getattr(args, "lane_assist", False),
                                   speed_assist=getattr(args, "speed_assist", False))
        dependencies = dependency_versions()
        with args.checkpoint.open("rb") as stream:
            controller_info = {"checkpoint": str(args.checkpoint), "sha256": file_digest(stream, "sha256").hexdigest(),
                               "lane_assist": controller.lane_assist,
                               "speed_assist": bool(controller.speed_assist),
                               "deterministic": True, "masks_previous_controls": controller.masks_previous_controls}
    env = make_env(args.split, idm=controller is None, render=args.render, spawn_lateral=args.spawn_lateral)
    observation_space = env.observation_space
    started = perf_counter()
    episodes = []
    try:
        with (output / "episodes.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=Episode.__dataclass_fields__)
            writer.writeheader()
            for seed in seeds:
                path = None if telemetry is None else telemetry / f"{seed}.npz"
                screenshot = output / "frame.png" if args.render else None
                episode = run_episode(env, seed, controller, path, screenshot=screenshot)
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
        "environment": scenario_config(args.split, render=args.render, spawn_lateral=args.spawn_lateral),
        "controller": controller_info,
        "observation": {"shape": observation_space.shape, "dtype": str(observation_space.dtype)},
        "action": {"shape": [2], "low": -1, "high": 1, "order": ["steering", "throttle_brake"]},
        "platform": platform.platform(),
        "python": platform.python_version(),
        "dependencies": dependencies,
        "evaluation_duration_seconds": perf_counter() - started,
        **summarize(episodes),
    }
    report["steps_per_second"] = report["steps"] / report["evaluation_duration_seconds"]
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description="Evaluate driving controllers on fixed MetaDrive seeds.")
    parser.add_argument("--policy", choices=("idm", "independent", "both", "ppo", "all"), default="both")
    parser.add_argument("--split", choices=SEEDS, default="test")
    subset = parser.add_mutually_exclusive_group()
    subset.add_argument("--limit", type=int, help="Evaluate only the first N seeds in the split.")
    subset.add_argument("--seed", type=int, help="Replay a single scenario from the chosen split.")
    parser.add_argument("--checkpoint", type=Path, help="Local PPO checkpoint ZIP produced by this project.")
    parser.add_argument("--render", action="store_true", help="Open a native MetaDrive 3D window.")
    parser.add_argument("--spawn-lateral", type=float, default=0.0,
                        help="IDM training spawn offset in meters from the lane center, positive toward the right.")
    parser.add_argument("--output", type=Path, required=True, help="Directory for episode CSV and summary JSON.")
    parser.add_argument("--telemetry", type=Path, help="Directory for compressed per-episode telemetry.")
    parser.add_argument("--lane-assist", action="store_true", help="Add lane feedback to neural steering")
    parser.add_argument("--speed-assist", action="store_true", help="Limit neural throttle using forward lidar")
    args = parser.parse_args()
    if args.speed_assist and args.policy != "ppo":
        parser.error("--speed-assist requires --policy ppo")
    if args.lane_assist and args.policy != "ppo":
        parser.error("--lane-assist requires --policy ppo")
    if not -1.0 <= args.spawn_lateral <= 1.0:
        parser.error("--spawn-lateral must be within one meter of the lane center")
    if args.spawn_lateral and (args.split != "train" or args.policy != "idm"):
        parser.error("--spawn-lateral changes only IDM demonstration runs on the training split")
    if args.limit is not None and not 1 <= args.limit <= len(SEEDS[args.split]):
        parser.error(f"--limit must be between 1 and {len(SEEDS[args.split])} for this split")
    if args.seed is not None and args.seed not in SEEDS[args.split]:
        parser.error("--seed must belong to the chosen split")
    needs_model = args.policy in ("ppo", "all")
    if needs_model and (args.checkpoint is None or not args.checkpoint.is_file()):
        parser.error("--policy ppo/all requires an existing --checkpoint ZIP")
    if args.render and (args.seed is None or args.policy in ("both", "all")):
        parser.error("--render requires an explicit --seed and a single policy")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    policies = {"both": ("idm", "independent"), "all": ("idm", "independent", "ppo")}.get(args.policy, (args.policy,))
    if needs_model:
        # Load the PyTorch DLLs before Panda3D initializes on Windows.
        import src.ppo

    for policy in policies:
        report = evaluate(policy, args)
        logging.info("%s completed %d episodes in %.1f seconds", policy, report["episodes"],
                     report["evaluation_duration_seconds"])


if __name__ == "__main__":
    main()
