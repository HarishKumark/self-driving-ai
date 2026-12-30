import argparse
import json
import logging
from pathlib import Path
from types import SimpleNamespace

from src.evaluate import evaluate


def main():
    parser = argparse.ArgumentParser(description="Rank PPO checkpoints using validation scenarios only.")
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    final = args.run / "final.zip"
    if not final.is_file():
        parser.error("The training run is missing final.zip")
    candidates = sorted((args.run / "checkpoints").glob("ppo_*_steps.zip"),
                        key=lambda path: int(path.stem.split("_")[1]), reverse=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    reports = [
        evaluate("ppo", SimpleNamespace(
            split="validation", limit=None, seed=None, output=args.output / checkpoint.stem,
            telemetry=None, checkpoint=checkpoint, render=False, spawn_lateral=0.0,
        ))
        for checkpoint in [final, *candidates]
    ]
    ranked = sorted(reports, key=lambda report: (
        report["success_rate"], -report["collision_rate"],
        report["mean_route_completion"], report["mean_reward"],
    ), reverse=True)
    selection = {
        "ranking": ["success_rate", "lower_collision_rate", "mean_route_completion", "mean_reward"],
        "selected": ranked[0]["controller"],
        "candidates": ranked,
    }
    (args.output / "selection.json").write_text(json.dumps(selection, indent=2) + "\n", encoding="utf-8")
    print(ranked[0]["controller"]["checkpoint"])


if __name__ == "__main__":
    main()
