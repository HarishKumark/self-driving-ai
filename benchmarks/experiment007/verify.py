"""Audit the paired validation counts without loading MetaDrive or model weights."""
import csv
import json
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).parent


def load(path):
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if [int(row["seed"]) for row in rows] != list(range(1000, 1050)):
        raise ValueError("Expected validation seeds 1000-1049 in order")
    return rows


def metrics(rows):
    def flagged(key):
        return {int(r["seed"]) for r in rows if r[key] == "True"}

    arrivals = flagged("success")
    collisions = flagged("collision")
    departures = flagged("out_of_road")
    clean = arrivals - collisions - departures
    print("arrivals, clean, crashes, departures, horizon", len(arrivals), len(clean),
          len(collisions), len(departures), len(flagged("horizon_reached")))
    for key in ("route_completion", "mean_abs_lateral_m", "reward"):
        print(key, mean(float(r[key]) for r in rows))
    return clean, collisions, departures


def main():
    baseline = load(ROOT.parent / "matched/validation/42-both.csv")
    candidate = load(ROOT / "episodes.csv")
    summary = json.loads((ROOT / "summary.json").read_text())
    old, old_crashes, old_departures = metrics(baseline)
    new, crashes, departures = metrics(candidate)
    for name, expected in (("recovered", sorted(new-old)), ("regressions", sorted(old-new)),
                           ("collision_rate", len(crashes)/50), ("clean_arrival_rate", len(new)/50),
                           ("road_departure_rate", len(departures)/50)):
        if summary[name] != expected:
            raise ValueError(name)
        print(name, expected)
    print("former departures now clean", sorted(old_departures & new))
    print("new crash seeds", sorted(crashes-old_crashes))
    for row in candidate:
        if int(row["seed"]) in crashes:
            print("crash seed, flank steps, last flank, last gap",
                  *(row[k] for k in ("seed", "flank_steps", "last_flank", "last_gap_m")))


if __name__ == "__main__":
    main()
