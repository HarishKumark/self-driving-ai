"""Matched CPU behavioural cloning from normal and recovery IDM drives."""

import argparse
import hashlib
import json
import shutil
import subprocess
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

from src.imitate import expert_examples, fit
from src.evaluate import evaluate
from src.scenarios import SEEDS
from src.select_checkpoint import RANKING, rank_key


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def provenance():
    root = Path(__file__).resolve().parents[1]
    git = shutil.which("git") or r"C:\Program Files\Git\cmd\git.exe"

    def query(*args):
        return subprocess.check_output([git, *args], cwd=root, text=True).strip()

    return {
        "commit": query("rev-parse", "HEAD"),
        "working_tree": query("status", "--porcelain"),
        "source_sha256": {p.name: digest(p) for p in sorted((root / "src").glob("*.py"))},
    }


def run(output, smoke, seed):
    started = perf_counter()
    train = list(SEEDS["train"][:3] if smoke else SEEDS["train"])
    validation = list(SEEDS["validation"][:2] if smoke else SEEDS["validation"])
    updates = 128 if smoke else 10000
    manifest = {
        "experiment": "003", "smoke": smoke, "git": provenance(), "training_seed": seed,
        "train": train, "validation": validation, "updates": updates, "batch_size": 128,
        "sampling": "uniform decisions with replacement, seeded torch.Generator",
        "recovery": "10 consecutive states within 0.15 m and 0.05 rad in steps 1-60",
        "datasets": {}, "models": {}, "ranking": RANKING,
    }
    output.mkdir(parents=True, exist_ok=False)

    def save():
        manifest["elapsed_seconds"] = perf_counter() - started
        temporary = output / "manifest.tmp"
        temporary.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        temporary.replace(output / "manifest.json")

    save()
    runs, batches = [], []
    for name, offset in (("normal", 0.0), ("left", -0.5), ("right", 0.5)):
        directory = output / name
        report = evaluate("idm", SimpleNamespace(
            split="train", limit=len(train), seed=None, render=False, spawn_lateral=offset,
            output=directory / "results", telemetry=directory,
        ))
        batch = expert_examples(directory, offset=offset, expected_seeds=train)
        runs.append(directory)
        batches.append(batch)
        manifest["datasets"][name] = {
            "offset_m": offset, "examples": len(batch[0]), "accepted": batch[2],
            "clean_episodes": round(report["clean_arrival_rate"] * len(train)),
            "collection": report,
            "files": {p.relative_to(directory).as_posix(): digest(p)
                      for p in sorted(directory.rglob("*")) if p.is_file()},
        }
        save()
        print(name, len(batch[0]), "accepted decisions", flush=True)

    for name, count, masked in (("BC-A", 1, False), ("BC-B", 3, False),
                                ("BC-C", 1, True), ("BC-D", 3, True)):
        directory = output / name
        training = fit(SimpleNamespace(
            output=directory, expert=runs[:count], epochs=1, seed=seed, mask_previous_controls=masked,
        ), batches[:count], updates=updates)
        checkpoint = directory / "final.zip"
        report = evaluate("ppo", SimpleNamespace(
            split="validation", limit=len(validation), seed=None, render=False, spawn_lateral=0.0,
            output=directory / "results", telemetry=directory / "diagnostics", checkpoint=checkpoint,
        ))
        if report["seeds"] != validation or report["controller"]["masks_previous_controls"] != masked:
            raise RuntimeError("Unexpected validation split or checkpoint mask")
        manifest["models"][name] = {"training": training, "validation": report}
        save()
    manifest["validation_order"] = sorted(
        manifest["models"], key=lambda name: rank_key(manifest["models"][name]["validation"]), reverse=True
    )
    save()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--full", action="store_true")
    args = parser.parse_args()
    if not 0 <= args.seed < 2**32:
        parser.error("Seed must be an unsigned 32-bit integer")
    run(args.output, args.smoke, args.seed)
