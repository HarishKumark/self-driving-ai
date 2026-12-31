"""Derive warning statistics from saved traces without simulator access."""
import argparse
import csv
import json
from pathlib import Path
from statistics import median

import numpy as np

from src.experiment008 import MODES, Predictor


def diagnose(folder):
    with (folder / "episodes.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    clean_warnings = []
    leads = {}
    lidar_warnings = []
    changed = []
    holds = 0
    for row in rows:
        seed = int(row["seed"])
        with np.load(folder / f"{seed}.npz") as data:
            t = data["traffic"]
            warnings = t[np.isfinite(t[:, 5])]
            if row["success"] == "True" and row["collision"] == row["out_of_road"] == "False":
                if len(warnings):
                    clean_warnings.append(seed)
            if folder.name == "predictive":
                holds += int(data["brake"].sum())
                if int(row["pedal_steps"]):
                    changed.append(seed)
            if row["vehicle_crash"] == "True":
                end = int(np.flatnonzero(data["crash_vehicle"])[0]) + 1
                recent = warnings[(warnings[:, 0] >= end - 20) & (warnings[:, 0] < end)]
                leads[seed] = int(end-recent[0, 0]) if len(recent) else 0
                # Replay sensor estimates without changing the recorded trajectory.
                predictor = Predictor()
                active = [predictor.update(scan, v)[1]
                          for scan, v in zip(data["lidar"], data["state"][:, 0], strict=True)]
                if any(active[max(0, end-20):end]):
                    lidar_warnings.append(seed)
    result = dict(vehicle_crash_warning_steps=leads,
                  median_warning_steps=median(leads.values()) if leads else None,
                  clean_with_diagnostic_warning=clean_warnings,
                  vehicle_crashes_with_lidar_brake_in_last_2s=lidar_warnings)
    if folder.name == "predictive":
        result.update(brake_active_steps=holds, pedal_changed_seeds=changed)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--initial", action="store_true")
    args = parser.parse_args()
    modes = MODES[:-1] if args.initial else MODES
    report = {mode: diagnose(args.root / mode) for mode in modes}
    path = args.root / ("initial_diagnostics.json" if args.initial else "diagnostics.json")
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(path)
