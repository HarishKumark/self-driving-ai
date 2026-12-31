"""Fit a PPO-compatible policy to successful IDM demonstrations."""

import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from src.ppo import PPO, dependency_versions, mask_previous_controls, torch
from src.scenarios import SEEDS, make_env
from src.train import PPO_SETTINGS


def expert_examples(run):
    with (run / "results" / "idm" / "episodes.csv").open(newline="", encoding="utf-8") as stream:
        episodes = list(csv.DictReader(stream))
    seeds = [int(row["seed"]) for row in episodes]
    if len(set(seeds)) != len(seeds) or any(seed not in SEEDS["train"] for seed in seeds):
        raise ValueError("Expected unique training seeds in the IDM episode CSV")
    observations, controls, used_seeds = [], [], []
    for seed, row in zip(seeds, episodes, strict=True):
        if row["success"] != "True" or row["collision"] != "False" or row["out_of_road"] != "False":
            continue
        with np.load(run / "idm" / f"{seed}.npz", allow_pickle=False) as trace:
            inputs = trace["observations"][:-1]
            targets = trace["applied_controls"]
        steps = int(row["steps"])
        if steps < 1 or inputs.shape != (steps, 259) or targets.shape != (steps, 2):
            raise ValueError(f"Invalid observation or control shape for seed {seed}")
        if not np.isfinite(inputs).all() or not np.all(np.abs(targets) <= 1):
            raise ValueError(f"Invalid observation or control values for seed {seed}")
        observations.append(inputs)
        controls.append(targets)
        used_seeds.append(seed)
    if not used_seeds:
        raise ValueError("No successful, collision-free training episodes found")
    return np.concatenate(observations), np.concatenate(controls), used_seeds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expert", type=Path, action="append", required=True,
                        help="Output folder from IDM data collection. Repeat to combine recordings.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mask-previous-controls", action="store_true",
                        help="Replace previous steering and pedal inputs with neutral values.")
    args = parser.parse_args()
    if args.epochs < 1 or args.seed < 0:
        parser.error("Use positive epochs and a nonnegative seed")

    if len({run.resolve() for run in args.expert}) != len(args.expert):
        parser.error("List each expert folder once")
    batches = [expert_examples(run) for run in args.expert]
    observations = np.concatenate([inputs for inputs, _, _ in batches])
    if args.mask_previous_controls:
        observations = mask_previous_controls(observations)
    controls = np.concatenate([targets for _, targets, _ in batches])
    seeds = sorted({seed for _, _, used_seeds in batches for seed in used_seeds})
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=False)
    env = make_env("train")
    started = perf_counter()
    try:
        model = PPO("MlpPolicy", env, device="cpu", seed=args.seed, **PPO_SETTINGS)
        policy = model.policy
        policy.set_training_mode(True)
        optimizer = torch.optim.Adam(policy.parameters(), lr=0.001)
        inputs = torch.as_tensor(observations, dtype=torch.float32)
        targets = torch.as_tensor(controls, dtype=torch.float32)
        loss_scale = targets.std(dim=0, unbiased=False).clamp_min(0.1)
        order = torch.Generator().manual_seed(args.seed)
        with (args.output / "loss.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(("epoch", "mean_scaled_squared_error"))
            for epoch in range(1, args.epochs + 1):
                total_loss = 0.0
                for indices in torch.randperm(len(inputs), generator=order).split(128):
                    predictions, _, _ = policy(inputs[indices], deterministic=True)
                    loss = ((predictions - targets[indices]) / loss_scale).square().mean()
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
                    total_loss += loss.item() * len(indices)
                writer.writerow((epoch, total_loss / len(inputs)))
        model.masks_previous_controls = args.mask_previous_controls
        model.save(args.output / "final")
        summary = {
            "method": "behavior cloning from IDM",
            "expert_runs": [
                {"directory": str(run), "seeds": used_seeds, "examples": len(inputs)}
                for run, (inputs, _, used_seeds) in zip(args.expert, batches, strict=True)
            ],
            "training_seeds": seeds, "examples": len(inputs), "epochs": args.epochs,
            "seed": args.seed, "batch_size": 128, "learning_rate": 0.001,
            "masks_previous_controls": args.mask_previous_controls,
            "loss_scale_steering_throttle": loss_scale.tolist(),
            "duration_seconds": perf_counter() - started, "dependencies": dependency_versions(),
        }
        (args.output / "training.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(f"Saved {args.output / 'final.zip'} after fitting {len(inputs)} examples from seeds {seeds}")
    finally:
        env.close()


if __name__ == "__main__":
    main()
