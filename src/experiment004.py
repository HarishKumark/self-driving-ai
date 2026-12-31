"""Compare balanced sampling and steering penalties with the frozen BC-D baseline."""
import argparse
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from src.experiment003 import digest, provenance
from src.imitate import expert_examples, fit
from src.ppo import torch
from src.evaluate import evaluate
from src.scenarios import SEEDS, scenario_config
from src.select_checkpoint import rank_key, RANKING

MASS = {"neutral": .4, "left": .2, "right": .2, "recover_left_spawn": .1, "recover_right_spawn": .1}
DEADBAND = .01
WINDOW = 30


def weights_for(steering, side):
    groups = {
        "neutral": (side == 0) & (steering.abs() <= DEADBAND),
        "left": (side == 0) & (steering > DEADBAND),
        "right": (side == 0) & (steering < -DEADBAND),
        "recover_left_spawn": side == -1,
        "recover_right_spawn": side == 1,
    }
    weights = torch.zeros_like(steering)
    for name, mask in groups.items():
        count = int(mask.sum())
        if count == 0:
            raise ValueError(f"No examples for {name}")
        weights[mask] = MASS[name] / count
    return weights


def extra_penalty(target, recovery, prediction, squared_error):
    neutral = target.abs() <= DEADBAND
    opposite = recovery & ~neutral & (target * prediction < 0)
    # Base loss averages two actuator errors. Triple the selected steering term.
    return (squared_error * (neutral | opposite)).mean()


def load_data(source, manifest):
    train = list(SEEDS["train"])
    if manifest["experiment"] != "003" or manifest["smoke"] or manifest["train"] != train:
        raise ValueError("Expected a complete Experiment 003 training split")
    runs, batches, sides = [], [], []
    for name, side in (("normal", 0), ("left", -1), ("right", 1)):
        folder = source / name
        dataset = manifest["datasets"][name]
        for relative, expected in dataset["files"].items():
            if digest(folder / relative) != expected:
                raise ValueError(f"Changed demonstration file {relative}")
        batch = expert_examples(folder, offset=side * .5, expected_seeds=train)
        if batch[2] != dataset["accepted"] or len(batch[0]) != dataset["examples"]:
            raise ValueError("Accepted data differs from BC-D")
        for seed in batch[2]:
            with np.load(folder / "idm" / f"{seed}.npz") as trace:
                sides.append(side * (np.arange(len(trace["applied_controls"])) < WINDOW))
        runs.append(folder)
        batches.append(batch)
    return runs, batches, torch.as_tensor(np.concatenate(sides))


def steering_metrics(folder, seeds):
    first, distance = [], []
    for seed in seeds:
        with np.load(folder / "diagnostics/ppo" / f"{seed}.npz") as trace:
            first.append(float(trace["applied_controls"][0, 0]))
            if len(trace["lateral_m"]) > WINDOW:
                distance.append(abs(float(trace["lateral_m"][WINDOW])))
    return {"mean_initial_steering": float(np.mean(first)),
            "mean_absolute_initial_steering": float(np.mean(np.abs(first))),
            "median_abs_lateral_m_3s": float(np.median(distance)) if distance else None,
            "episodes_at_3s": len(distance)}


def run(source, output):
    started = perf_counter()
    original = json.loads((source / "manifest.json").read_text())
    baseline = original["models"]["BC-D"]
    settings = baseline["training"]
    validation = list(SEEDS["validation"])
    report = baseline["validation"]
    if (report["seeds"] != validation or report["environment"] != scenario_config("validation")
            or digest(source / "BC-D/final.zip") != report["controller"]["sha256"]
            or not settings["masks_previous_controls"] or settings["batch_size"] != 128
            or settings["epochs"] != 1 or settings["updates_per_epoch"] != 10000):
        raise ValueError("Incompatible BC-D baseline")
    runs, batches, side = load_data(source, original)
    torch.set_num_threads(1)
    target = torch.as_tensor(np.concatenate([batch[1][:, 0] for batch in batches]))
    weights = weights_for(target, side)
    recovery = side != 0

    def penalty(indices, prediction, errors):
        return extra_penalty(target[indices], recovery[indices], prediction, errors)

    output.mkdir(parents=True, exist_ok=False)
    models = {"BC-D": dict(baseline, diagnostics=steering_metrics(source / "BC-D", validation))}
    manifest = {
        "experiment": "004", "git": provenance(), "source": str(source),
        "source_manifest_sha256": digest(source / "manifest.json"), "examples": len(target),
        "sampling_mass": MASS, "deadband": DEADBAND, "recovery_steps": WINDOW,
        "steering_multiplier": 3, "models": models, "ranking": RANKING,
    }
    for name, balance, weighted in (("BC-E", True, False), ("BC-F", False, True), ("BC-G", True, True)):
        folder = output / name
        training = fit(SimpleNamespace(
            output=folder, expert=runs, epochs=1, seed=settings["seed"], mask_previous_controls=True,
        ), batches, updates=settings["updates_per_epoch"], sampling_weights=weights if balance else None,
            steering_loss=penalty if weighted else None)
        print(f"Validating {name}", flush=True)
        result = evaluate("ppo", SimpleNamespace(
            split="validation", limit=None, seed=None, render=False, spawn_lateral=0.0,
            output=folder / "results", telemetry=folder / "diagnostics", checkpoint=folder / "final.zip",
        ))
        models[name] = dict(training=training, validation=result, balanced=balance,
                            weighted=weighted, diagnostics=steering_metrics(folder, validation))
        manifest["validation_order"] = sorted(models, key=lambda k: rank_key(models[k]["validation"]), reverse=True)
        manifest["elapsed_seconds"] = perf_counter() - started
        temp = output / "manifest.tmp"
        temp.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        temp.replace(output / "manifest.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.source, args.output)
