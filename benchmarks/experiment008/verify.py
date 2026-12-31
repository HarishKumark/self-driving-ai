"""Check matched Experiment 008 results. Add --traces for local NPZ telemetry."""
import argparse
import json
from hashlib import sha256
from pathlib import Path
from statistics import median

from benchmarks.matched.verify import audit, paired
from src.scenarios import scenario_config

ROOT = Path(__file__).resolve().parent
CHECKPOINT = "77341de7e81ca49f4741cbfb60a6f409a8e87a703aab9062f36accf36e31a847"
INITIAL = ("frozen", "steering", "braking", "full")


def check_manifest(manifest, mode, reference):
    expected = dict(mode=mode, device="cpu", checkpoint_sha256=CHECKPOINT, training_seed=42,
                    environment=dict(scenario_config("validation"), start_seed=1100, num_scenarios=100),
                    lane_assist=True, speed_assist=True, deterministic=True)
    for key in ("dependencies", "platform", "python", "smoke"):
        expected[key] = reference[key]
    for key, value in expected.items():
        if manifest[key] != value:
            raise ValueError(f"{mode}: mismatched {key}")
    for name in ("controller.py", "evaluate.py", "ppo.py", "scenarios.py", "experiment007.py"):
        if manifest["sources"][name] != reference["sources"][name]:
            raise ValueError(f"{mode}: mismatched {name}")


def check_trace(path, row):
    import numpy as np
    from src.experiment008 import Predictor, conflict_time

    if sha256(path.read_bytes()).hexdigest() != row["trace_sha256"]:
        raise ValueError(f"Trace checksum mismatch {path}")
    n = int(row["steps"])
    with np.load(path) as data:
        for name in data.files:
            if name != "traffic" and len(data[name]) != n:
                raise ValueError(f"Misaligned {name} in {path}")
        for name in ("neural", "assisted", "requested", "applied"):
            a = data[name]
            if a.shape != (n, 2) or not np.all(np.abs(a) <= 1):
                raise ValueError(f"Invalid {name} in {path}")
        np.testing.assert_allclose(data["requested"], data["applied"], atol=1e-6)
        np.testing.assert_allclose(data["progress"][-1], float(row["route_completion"]))
        if path.parent.name == "predictive":
            predictor = Predictor()
            estimates = [predictor.update(scan, speed)
                         for scan, speed in zip(data["lidar"], data["state"][:, 0], strict=True)]
            ttc, brake = zip(*estimates)
            np.testing.assert_allclose(data["lidar_ttc"], ttc)
            np.testing.assert_array_equal(data["brake"], brake)
            np.testing.assert_array_equal(data["requested"][:, 1],
                                          np.where(brake, -1., data["assisted"][:, 1]))
        changed = data["requested"] != data["assisted"]
        counts = dict(base_steps=np.any(data["neural"] != data["assisted"], axis=1).sum(),
                      steering_steps=changed[:, 0].sum(), pedal_steps=changed[:, 1].sum(),
                      off_lane_steps=(~data["on_lane"]).sum())
        if any(int(row[k]) != v for k, v in counts.items()):
            raise ValueError(f"Incorrect intervention counts in {path}")
        if (data["crash"].any() != row["collision"] or data["out_of_road"].any() != row["out_of_road"]
                or str(data["crash_vehicle"].any()) != row["vehicle_crash"]):
            raise ValueError(f"Incorrect event flags in {path}")
        traffic = data["traffic"]
        if not np.all((traffic[:, 0] >= 0) & (traffic[:, 0] < n)):
            raise ValueError(f"Invalid traffic indices in {path}")
        np.testing.assert_allclose(traffic[:, 5], [conflict_time(*r[1:5]) for r in traffic])


def compare_smoke(root, smoke, modes):
    """Object sets may enumerate the same neighboring vehicles in a different order."""
    import numpy as np

    for mode in modes:
        for seed in (1100, 1101):
            name = f"{seed}.npz"
            with np.load(root / mode / name) as full, np.load(smoke / mode / name) as short:
                for key in full.files:
                    if key == "traffic":
                        np.testing.assert_array_equal(sorted(map(tuple, full[key])), sorted(map(tuple, short[key])))
                    else:
                        np.testing.assert_array_equal(full[key], short[key])


def compare(old, new):
    before = {int(r["seed"]) for r in old if r["clean"]}
    after = {int(r["seed"]) for r in new if r["clean"]}
    return dict(recovered=sorted(after-before), regressions=sorted(before-after),
                new_collisions=[int(b["seed"]) for a, b in zip(old, new, strict=True)
                                if b["collision"] and not a["collision"]])


def check_diagnostics(rows, diagnostic, mode):
    vehicle = {int(r["seed"]) for r in rows if r["vehicle_crash"] == "True"}
    clean = {int(r["seed"]) for r in rows if r["clean"]}
    leads = diagnostic["vehicle_crash_warning_steps"]
    if set(map(int, leads)) != vehicle or any(not 0 <= n <= 20 for n in leads.values()):
        raise ValueError(f"{mode}: invalid warning windows")
    if leads and median(leads.values()) != diagnostic["median_warning_steps"]:
        raise ValueError(f"{mode}: incorrect median")
    for key, allowed in [("clean_with_diagnostic_warning", clean),
                         ("vehicle_crashes_with_lidar_brake_in_last_2s", vehicle)]:
        values = diagnostic[key]
        if values != sorted(set(values)) or not set(values) <= allowed:
            raise ValueError(f"{mode}: unexpected {key}")
    if mode == "predictive":
        changed = [int(r["seed"]) for r in rows if int(r["pedal_steps"])]
        if changed != diagnostic["pedal_changed_seeds"]:
            raise ValueError("Predictive intervention seeds disagree")
        if not sum(int(r["pedal_steps"]) for r in rows) <= diagnostic["brake_active_steps"] <= sum(
                int(r["steps"]) for r in rows):
            raise ValueError("Impossible brake duration")


def verify(root, modes, traces=False, smoke=False):
    results = {}
    diagnostics = root / "diagnostics.json"
    if root == ROOT or diagnostics.exists():
        diagnostics = json.loads(diagnostics.read_text())
    else:
        diagnostics = None
    seeds = list(range(1100, 1102 if smoke else 1200))
    for mode in modes:
        folder = root / mode
        manifest = json.loads((folder / "manifest.json").read_text())
        if not results:
            reference = manifest
        if manifest["smoke"] != smoke:
            raise ValueError("Unexpected smoke flag")
        check_manifest(manifest, mode, reference)
        path = folder / "episodes.csv"
        if sha256(path.read_bytes()).hexdigest() != manifest["episodes_sha256"]:
            raise ValueError(f"Episode checksum mismatch {path}")
        report = dict(manifest["summary"], seeds=manifest["seeds"],
                      evaluation_duration_seconds=manifest["seconds"],
                      steps_per_second=manifest["steps_per_second"])
        rows = audit(path, report, seeds)
        results[mode] = rows
        if diagnostics is not None:
            check_diagnostics(rows, diagnostics[mode], mode)
            if traces:
                from benchmarks.experiment008.diagnose import diagnose
                if json.loads(json.dumps(diagnose(folder))) != diagnostics[mode]:
                    raise ValueError(f"{mode}: diagnostic replay mismatch")
        for row in rows:
            for key in ("base_steps", "steering_steps", "pedal_steps", "off_lane_steps"):
                if not 0 <= int(row[key]) <= int(row["steps"]):
                    raise ValueError(f"Invalid {key}")
            if mode in ("frozen", "braking") and int(row["steering_steps"]):
                raise ValueError("Unexpected steering change")
            if mode in ("frozen", "steering") and int(row["pedal_steps"]):
                raise ValueError("Unexpected pedal change")
        if traces:
            for row in rows:
                check_trace(folder / (row["seed"] + ".npz"), row)
        print(mode, manifest["summary"])
        print("intervention steps", {k: sum(int(r[k]) for r in rows)
                                     for k in ("base_steps", "steering_steps", "pedal_steps")})
        bases = ("frozen", "steering", "full") if mode == "predictive" else ("frozen",)
        for base in bases:
            if base in results and mode != base:
                print("vs", base, compare(results[base], rows),
                      "paired clean p", paired(rows, results[base], "clean")["exact_mcnemar_two_sided"])
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", default=ROOT)
    parser.add_argument("--traces", action="store_true")
    parser.add_argument("--initial", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--compare-smoke", type=Path)
    args = parser.parse_args()
    modes = INITIAL if args.initial else (*INITIAL, "predictive")
    verify(args.root, modes, args.traces, args.smoke)
    if args.compare_smoke:
        compare_smoke(args.root, args.compare_smoke, modes)
