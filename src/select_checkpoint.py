import argparse
import json
import logging
from pathlib import Path
from types import SimpleNamespace

from src.evaluate import evaluate


RANKING = ["clean_arrival_rate", "mean_route_completion", "lower_road_departure_rate",
           "lower_collision_rate", "success_rate", "mean_reward"]


def rank_key(report):
    return tuple(-report[key[6:]] if key.startswith("lower_") else report[key] for key in RANKING)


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
    ranked = sorted(reports, key=rank_key, reverse=True)
    selection = {
        "ranking": RANKING,
        "selected": ranked[0]["controller"],
        "candidates": ranked,
    }
    (args.output / "selection.json").write_text(json.dumps(selection, indent=2) + "\n", encoding="utf-8")
    print(ranked[0]["controller"]["checkpoint"])


if __name__ == "__main__":
    main()
