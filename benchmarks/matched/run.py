"""Reproduce one fixed 100-scenario benchmark in a fresh output directory."""
import argparse
import hashlib
import logging
from pathlib import Path
from types import SimpleNamespace

from src.evaluate import evaluate
from src.scenarios import RESERVED_FINAL, SEEDS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("policy", choices=("idm", "independent", "hybrid"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    hybrid = args.policy == "hybrid"
    if hybrid:
        if not args.checkpoint or hashlib.sha256(args.checkpoint.read_bytes()).hexdigest() != (
            "77341de7e81ca49f4741cbfb60a6f409a8e87a703aab9062f36accf36e31a847"
        ):
            parser.error("Expected the frozen BC-E checkpoint from training seed 42")
    elif args.checkpoint:
        parser.error("Only the hybrid uses a checkpoint")
    if RESERVED_FINAL != range(3000, 3100) or any(set(RESERVED_FINAL).intersection(v) for v in SEEDS.values()):
        parser.error("Unexpected or overlapping benchmark split")
    logging.basicConfig(level=logging.INFO)
    SEEDS["final"] = RESERVED_FINAL
    try:
        evaluate("ppo" if hybrid else args.policy, SimpleNamespace(
            split="final", limit=None, seed=None, render=False, spawn_lateral=0.,
            output=args.output, telemetry=None, checkpoint=args.checkpoint,
            lane_assist=hybrid, speed_assist=hybrid,
        ))
    finally:
        del SEEDS["final"]


if __name__ == "__main__":
    main()
