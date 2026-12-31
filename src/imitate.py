"""Fit a PPO-compatible policy to successful IDM demonstrations."""

import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from src.ppo import PPO, dependency_versions, mask_previous_controls, torch
from src.scenarios import SEEDS, make_env, scenario_config
from src.train import PPO_SETTINGS


def recovered(lateral, heading):
    # Ten consecutive centred, aligned decisions in the first six simulated seconds.
    settled = (np.abs(lateral[1:61]) <= 0.15) & (np.abs(heading[1:61]) <= 0.05)
    if len(settled) < 10:
        return False
    return bool(np.lib.stride_tricks.sliding_window_view(settled, 10).all(axis=1).any())


def validate_trace(trace, steps, seed, offset):
    observations = trace["observations"]
    actions = trace["applied_controls"]
    if steps < 1 or observations.shape != (steps + 1, 259) or actions.shape != (steps, 2):
        raise ValueError(f"Invalid observation or control shape for seed {seed}")
    if not np.all((observations >= 0) & (observations <= 1)) or not np.all(np.abs(actions) <= 1):
        raise ValueError(f"Invalid observation or control values for seed {seed}")
    if not np.allclose(2 * observations[1:, 5:7] - 1, actions, atol=1e-6):
        raise ValueError(f"Misaligned controls for seed {seed}")
    if offset is not None:
        lateral, heading = trace["lateral_m"], trace["heading_error_rad"]
        if any(a.shape != (steps + 1,) or not np.isfinite(a).all() for a in (lateral, heading)):
            raise ValueError("Invalid geometry")
        if trace["seed"].item() != seed or not np.isclose(lateral[0], offset, atol=0.02):
            raise ValueError("Seed or spawn offset mismatch")
        requested = trace["requested_controls"]
        if requested.shape != actions.shape or not np.allclose(requested, actions, atol=1e-6):
            raise ValueError("IDM request and actuator mismatch")
        if trace["collision"].any() or "arrive_dest" not in trace["termination_reason"].item().split("+"):
            raise ValueError("Episode outcome mismatch")
        if offset and not recovered(lateral, heading):
            return None
    return observations[:-1], actions


def expert_examples(run, *, offset=None, expected_seeds=None):
    with (run / "results" / "idm" / "episodes.csv").open(newline="", encoding="utf-8") as stream:
        episodes = list(csv.DictReader(stream))
    seeds = [int(row["seed"]) for row in episodes]
    if len(set(seeds)) != len(seeds) or any(seed not in SEEDS["train"] for seed in seeds):
        raise ValueError("Expected unique training seeds in the IDM episode CSV")
    if offset is not None:
        report = json.loads((run / "results/idm/summary.json").read_text())
        if (report["policy"] != "idm" or report["split"] != "train" or seeds != report["seeds"]
                or seeds != expected_seeds or report["environment"] != scenario_config("train", spawn_lateral=offset)):
            raise ValueError("Unexpected demonstration provenance")
    observations, controls, used_seeds = [], [], []
    for seed, row in zip(seeds, episodes, strict=True):
        if row["success"] != "True" or row["collision"] != "False" or row["out_of_road"] != "False":
            continue
        with np.load(run / "idm" / f"{seed}.npz", allow_pickle=False) as trace:
            pair = validate_trace(trace, int(row["steps"]), seed, offset)
        if pair is None:
            continue
        inputs, targets = pair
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
    fit(args, batches)


def fit(args, batches, *, updates=None, sampling_weights=None, steering_loss=None):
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
        # Matched experiments use the same normal-data loss weights for all four arms.
        reference = targets if updates is None else torch.as_tensor(batches[0][1], dtype=torch.float32)
        loss_scale = reference.std(dim=0, unbiased=False).clamp_min(0.1)
        order = torch.Generator().manual_seed(args.seed)
        with (args.output / "loss.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(("epoch", "mean_scaled_squared_error"))
            for epoch in range(1, args.epochs + 1):
                total_loss = 0.0
                if updates is None:
                    indices_for_epoch = torch.randperm(len(inputs), generator=order)
                elif sampling_weights is not None:
                    indices_for_epoch = torch.multinomial(
                        sampling_weights, updates * 128, replacement=True, generator=order
                    )
                else:
                    indices_for_epoch = torch.randint(len(inputs), (updates * 128,), generator=order)
                for indices in indices_for_epoch.split(128):
                    predictions, _, _ = policy(inputs[indices], deterministic=True)
                    errors = ((predictions - targets[indices]) / loss_scale).square()
                    loss = errors.mean()
                    if steering_loss is not None:
                        loss = loss + steering_loss(indices, predictions[:, 0], errors[:, 0])
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
                    total_loss += loss.item() * len(indices)
                writer.writerow((epoch, total_loss / len(indices_for_epoch)))
        model.masks_previous_controls = args.mask_previous_controls
        model.save(args.output / "final")
        summary = {
            "method": "behavior cloning from IDM",
            "expert_runs": [
                {"directory": str(run), "seeds": used_seeds, "examples": len(inputs)}
                for run, (inputs, _, used_seeds) in zip(args.expert, batches, strict=True)
            ],
            "training_seeds": seeds, "examples": len(inputs), "epochs": args.epochs,
            "updates_per_epoch": updates, "device": "cpu", "network": PPO_SETTINGS["policy_kwargs"],
            "seed": args.seed, "batch_size": 128, "learning_rate": 0.001,
            "masks_previous_controls": args.mask_previous_controls,
            "loss_scale_steering_throttle": loss_scale.tolist(),
            "duration_seconds": perf_counter() - started, "dependencies": dependency_versions(),
        }
        (args.output / "training.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(f"Saved {args.output / 'final.zip'} after fitting {len(inputs)} examples from seeds {seeds}")
        return summary
    finally:
        env.close()


if __name__ == "__main__":
    main()
