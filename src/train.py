import argparse
import json
import platform
from pathlib import Path
from time import perf_counter

import gymnasium as gym
import numpy as np
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.logger import configure
from stable_baselines3.common.monitor import Monitor

from src.ppo import PPO, dependency_versions, mask_previous_controls, torch
from src.scenarios import SEEDS, make_env, scenario_config


PPO_SETTINGS = {
    "learning_rate": 0.0003,
    "n_steps": 1024,
    "batch_size": 128,
    "n_epochs": 5,
    "gamma": 0.99,
    "gae_lambda": 0.95,
    "clip_range": 0.2,
    "ent_coef": 0.01,
    "vf_coef": 0.5,
    "max_grad_norm": 0.5,
    "policy_kwargs": {"net_arch": {"pi": [64, 64], "vf": [64, 64]}},
}


class TrainingScenarios(gym.ObservationWrapper):
    """Use every training scenario once per shuffled cycle."""

    def __init__(self, env):
        super().__init__(env)
        self.remaining = iter(())
        self.scenario_rng = np.random.default_rng()
        self.masks_previous_controls = False

    def observation(self, observation):
        return mask_previous_controls(observation) if self.masks_previous_controls else observation

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.scenario_rng = np.random.default_rng(seed)
            self.remaining = iter(())
        scenario = next(self.remaining, None)
        if scenario is None:
            self.remaining = iter(self.scenario_rng.permutation(SEEDS["train"]))
            scenario = next(self.remaining)
        observation, info = self.env.reset(seed=int(scenario))
        return self.observation(observation), info


def main():
    parser = argparse.ArgumentParser(description="Train a CPU PPO policy on seeded MetaDrive scenarios.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=32768)
    parser.add_argument("--checkpoint-every", type=int, default=8192)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--initialize-from", type=Path, help="Start with policy weights from a local PPO checkpoint.")
    args = parser.parse_args()
    rollout = PPO_SETTINGS["n_steps"]
    if any(value < rollout or value % rollout for value in (args.steps, args.checkpoint_every)):
        parser.error(f"--steps and --checkpoint-every must be positive multiples of {rollout}")
    if args.seed < 0 or args.threads < 1:
        parser.error("Set a nonnegative seed and at least one CPU thread")
    if args.initialize_from is not None and not args.initialize_from.is_file():
        parser.error("--initialize-from must point to an existing checkpoint ZIP")
    torch.set_num_threads(args.threads)
    args.output.mkdir(parents=True, exist_ok=False)
    metadata = {
        "status": "running",
        "seed": args.seed,
        "requested_steps": args.steps,
        "checkpoint_every": args.checkpoint_every,
        "cpu_threads": args.threads,
        "device": "cpu",
        "policy": "MlpPolicy",
        "parameters": PPO_SETTINGS,
        "initialize_from": str(args.initialize_from) if args.initialize_from else None,
        "train_seeds": list(SEEDS["train"]),
        "environment": scenario_config("train"),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "dependencies": dependency_versions(),
    }
    manifest = args.output / "training.json"
    manifest.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    scenarios = TrainingScenarios(make_env("train"))
    env = Monitor(scenarios, str(args.output / "train"),
                  info_keywords=("env_seed", "route_completion", "arrive_dest", "crash"))
    started = perf_counter()
    try:
        model = PPO("MlpPolicy", env, device="cpu", seed=args.seed, **PPO_SETTINGS)
        if args.initialize_from:
            initial = PPO.load(args.initialize_from, device="cpu")
            if initial.observation_space != env.observation_space or initial.action_space != env.action_space:
                raise ValueError("Checkpoint observation and action spaces must match the training environment")
            model.policy.load_state_dict(initial.policy.state_dict())
            scenarios.masks_previous_controls = getattr(initial, "masks_previous_controls", False)
            model.masks_previous_controls = scenarios.masks_previous_controls
        metadata["masks_previous_controls"] = scenarios.masks_previous_controls
        model.set_logger(configure(str(args.output), ["stdout", "csv"]))
        callback = CheckpointCallback(
            save_freq=args.checkpoint_every, save_path=str(args.output / "checkpoints"), name_prefix="ppo",
        )
        model.learn(total_timesteps=args.steps, callback=callback)
        model.save(args.output / "final")
        duration = perf_counter() - started
        metadata.update(status="complete", actual_steps=model.num_timesteps, duration_seconds=duration,
                        steps_per_second=model.num_timesteps / duration,
                        trainable_parameters=sum(p.numel() for p in model.policy.parameters() if p.requires_grad))
    except BaseException:
        metadata.update(status="interrupted_or_failed", duration_seconds=perf_counter() - started)
        raise
    finally:
        env.close()
        manifest.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
