"""Audit matched results using the Python standard library."""
import csv
import json
from math import comb, isclose
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parent


def audit(path, report, seeds):
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if [int(row["seed"]) for row in rows] != seeds or report["seeds"] != seeds:
        raise ValueError(f"Missing, duplicate or unmatched seeds in {path}")
    for row in rows:
        for key in ("success", "collision", "out_of_road", "horizon_reached"):
            row[key] = {"True": True, "False": False}[row[key]]
        row["clean"] = row["success"] and not (row["collision"] or row["out_of_road"])
    metrics = {
        "episodes": len(rows),
        "steps": sum(int(row["steps"]) for row in rows),
        "horizon_episodes": sum(row["horizon_reached"] for row in rows),
        "out_of_road_episodes": sum(row["out_of_road"] for row in rows),
    }
    for field, name in (("success", "success_rate"), ("clean", "clean_arrival_rate"),
                        ("collision", "collision_rate"), ("out_of_road", "road_departure_rate"),
                        ("route_completion", "mean_route_completion"), ("reward", "mean_reward"),
                        ("mean_abs_lateral_m", "mean_abs_lateral_m")):
        if name in report or field != "mean_abs_lateral_m":
            metrics[name] = mean(float(row[field]) for row in rows)
    metrics["steps_per_second"] = metrics["steps"] / report["evaluation_duration_seconds"]
    for name, value in metrics.items():
        if not isclose(report[name], value, abs_tol=1e-10):
            raise ValueError(f"{path} disagrees with {name}")
    return rows


def paired(hybrid, baseline, field):
    differences = [a[field] - b[field] for a, b in zip(hybrid, baseline, strict=True)]
    plus, minus = differences.count(1), differences.count(-1)
    n = plus + minus
    p = min(1., 2 * sum(comb(n, k) for k in range(min(plus, minus) + 1)) / 2**n)
    delta = mean(differences)
    radius = 1.96 * stdev(differences) / len(differences)**.5
    return dict(hybrid_only=plus, baseline_only=minus,
                both=sum(a[field] and b[field] for a, b in zip(hybrid, baseline, strict=True)),
                difference=delta, approximate_95_ci=[delta - radius, delta + radius],
                exact_mcnemar_two_sided=p)


def main():
    frozen = json.loads((ROOT / "selection.json").read_text())
    for name, report in frozen["validation"].items():
        audit(ROOT / "validation" / (name.replace(" ", "-") + ".csv"), report, list(range(1000, 1050)))
    seeds = list(range(3000, 3100))
    if frozen["seeds"] != seeds:
        raise ValueError("Unexpected frozen seeds")
    results = {}
    for policy in ("ppo", "idm", "independent"):
        folder = ROOT / "final" / policy
        report = json.loads((folder / "summary.json").read_text())
        if report["split"] != "final" or report["policy"] != policy:
            raise ValueError("Incorrect policy or split")
        if policy == "ppo":
            reference = report
            for key, value in frozen["controller"].items():
                if key != "checkpoint" and report["controller"][key] != value:
                    raise ValueError(f"Frozen controller mismatch for {key}")
        for key in ("environment", "observation", "action", "python", "platform"):
            if report[key] != reference[key]:
                raise ValueError(f"Unmatched {key}")
        for key in ("metadrive-simulator", "numpy", "gymnasium", "panda3d"):
            if report["dependencies"][key] != reference["dependencies"][key]:
                raise ValueError(f"Unmatched {key}")
        results[policy] = audit(folder / "episodes.csv", report, seeds)
    print(json.dumps({name: {field: paired(results["ppo"], results[name], field)
                            for field in ("clean", "collision", "out_of_road")}
                      for name in ("idm", "independent")}, indent=2))


if __name__ == "__main__":
    main()
