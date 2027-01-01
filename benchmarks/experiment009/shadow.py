"""Measure isolated predictor changes on the exact original 008 trajectory."""
import argparse
import csv
from math import atan2, sin, cos
from pathlib import Path

import numpy as np

from benchmarks.experiment009.analyze import RECOVERED, REGRESSIONS
from src.experiment009 import CrossingBrake


def shadow(folder, seed):
    with np.load(folder/f"{seed}.npz") as a, np.load(folder/f"{seed}.motion.npz") as m:
        headings = m["heading"]
        step = int(np.flatnonzero(a["brake"])[0])
        delta = headings[step]-headings[step-2]
        result = dict(seed=seed, step=step, yaw_rad=atan2(sin(delta),cos(delta)))
        for mode in ("predictive", "rotation", "association"):
            tracker = CrossingBrake(mode)
            for i in range(step-2, step+1):
                ttc, _ = tracker.update(a["lidar"][i], a["state"][i,0], headings[i])
            if mode == "predictive":
                np.testing.assert_allclose(ttc, a["lidar_ttc"][step])
                trigger = min((r for r in tracker.records if r[0]==2), key=lambda r:r[9])[1]
            row = next(r for r in tracker.records if r[:2] == (2,trigger))
            for key, value in zip(("previous","vx","vy","residual","confidence","ttc"),
                                  (row[2], *row[5:])):
                result[f"{mode}_{key}"] = value
            result[f"{mode}_min_ttc"] = ttc
        return {k:round(float(v),5) if isinstance(v,(float,np.floating)) else v for k,v in result.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    with (args.root/"shadow.csv").open("w", newline="") as stream:
        for seed in REGRESSIONS+RECOVERED:
            row = shadow(args.root/"predictive", seed)
            if seed == REGRESSIONS[0]:
                writer = csv.DictWriter(stream,fieldnames=row)
                writer.writeheader()
            writer.writerow(row)
