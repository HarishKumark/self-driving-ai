"""Audit Experiment 009 and rebuild the comparison and chart."""
import argparse
import csv
import json
from hashlib import sha256
from math import isclose
from pathlib import Path

from benchmarks.experiment008.verify import check_manifest, check_trace, compare
from benchmarks.matched.verify import audit

ROOT = Path(__file__).parent.resolve()
MODES = ("steering", "predictive", "rotation", "association")
TARGETS = dict(clean_min=.85, collision_max=.12, departure_max=.01, completion_min=.91,
               regressions_max=2)


def replay(folder, row):
    import numpy as np
    from src.experiment009 import CrossingBrake

    path = folder / (row["seed"]+".npz")
    motion = path.with_suffix(".motion.npz")
    check_trace(path, row)
    if sha256(motion.read_bytes()).hexdigest() != row["motion_sha256"]:
        raise ValueError(f"Incorrect motion hash {path}")
    with np.load(path) as d, np.load(motion) as m:
        v = d["state"][:, 0]
        if not isclose(float(row["mean_speed_mps"]), float(v.mean())):
            raise ValueError("Mean speed mismatch")
        tracker = CrossingBrake(folder.name)
        predicted = [tracker.update(scan, speed, heading)
                     for scan, speed, heading in zip(d["lidar"], v, m["heading"], strict=True)]
        np.testing.assert_allclose(np.asarray(tracker.records).reshape(-1,10), m["associations"])
        if folder.name != "steering":
            ttc, brake = zip(*predicted)
            np.testing.assert_allclose(d["lidar_ttc"], ttc)
            np.testing.assert_array_equal(d["brake"], brake)
            np.testing.assert_array_equal(d["requested"][:,1], np.where(brake,-1.,d["assisted"][:,1]))
            if sum(brake) != int(row["active_steps"]):
                raise ValueError("Active steps mismatch")


def read(folder, reference, traces, smoke):
    mode = folder.name
    meta = json.loads((folder/"manifest.json").read_text())
    check_manifest(meta, mode, reference)
    if (meta["smoke"] != smoke or meta["rotation"] != (mode in ("rotation","combined"))
            or meta["unique"] != (mode in ("association","combined")) or meta["gate_m"] != 2.5):
        raise ValueError("Incorrect ablation")
    if meta["sources"] != reference["sources"] or meta["git_head"] != reference["git_head"]:
        raise ValueError("Unmatched source")
    original = json.loads((ROOT.parent/"experiment008/predictive/manifest.json").read_text())
    for k in ("dependencies", "platform", "python", "environment", "checkpoint_sha256"):
        if original[k] != meta[k]:
            raise ValueError(f"008 mismatch {k}")
    if original["sources"].items() - meta["sources"].items():
        raise ValueError("Baseline source changed")
    path = folder/"episodes.csv"
    if sha256(path.read_bytes()).hexdigest() != meta["episodes_sha256"]:
        raise ValueError("Episode checksum mismatch")
    report = dict(meta["summary"], seeds=meta["seeds"], evaluation_duration_seconds=meta["seconds"],
                  steps_per_second=meta["steps_per_second"])
    seeds = list(range(1100,1102 if smoke else 1200))
    rows = audit(path, report, seeds)
    if mode in ("steering","predictive"):
        with (ROOT.parent/"experiment008"/mode/"episodes.csv").open(newline="") as stream:
            baseline = list(csv.DictReader(stream))[:len(rows)]
        for a,b in zip(rows, baseline, strict=True):
            for key in b.keys()-{"trace_sha256"}:
                if str(a[key]) != b[key]:
                    raise ValueError(f"Baseline drift {mode} {a['seed']} {key}")
    for r in rows:
        if not 0 <= int(r["pedal_steps"]) <= int(r["active_steps"]) <= int(r["steps"]):
            raise ValueError("Invalid brake count")
        if mode == "steering" and int(r["active_steps"]):
            raise ValueError("Unexpected intervention")
        if traces:
            replay(folder, r)
    total = report["steps"]
    changed = sum(int(r["pedal_steps"]) for r in rows)
    summary = dict(meta["summary"], seconds=meta["seconds"], steps_per_second=meta["steps_per_second"],
                   timeout_rate=report["horizon_episodes"]/len(rows),
                   speed_mps=sum(float(r["mean_speed_mps"])*int(r["steps"]) for r in rows)/total,
                   pedal_steps=changed, intervention_rate=changed/total,
                   active_steps=sum(int(r["active_steps"]) for r in rows),
                   affected_routes=sum(int(r["pedal_steps"])>0 for r in rows))
    return rows, summary


def supports_combination(result):
    base = result["predictive"]
    return all((r["clean_arrival_rate"] > base["clean_arrival_rate"] or
                r["collision_rate"] < base["collision_rate"]) and
               r["road_departure_rate"] <= base["road_departure_rate"]
               for r in (result["rotation"],result["association"]))


def chart(result):
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="880" height="330" viewBox="0 0 880 330">',
           '<rect width="100%" height="100%" fill="#f5f8fa"/>',
           '<g font-family="Segoe UI, sans-serif" fill="#163247">',
           '<text x="24" y="34" font-size="22" font-weight="bold">Experiment 009 · MetaDrive development</text>',
           '<text x="24" y="59">Episodes per 100 matched routes · seeds 1100–1199</text>']
    for j,(key,label,color) in enumerate([("clean_arrival_rate","Clean","#087d75"),
                                          ("collision_rate","Crash","#bc4232"),
                                          ("road_departure_rate","Departure","#946520")]):
        x = 225+215*j
        svg.append(f'<text x="{x}" y="95" font-weight="bold">{label}</text>')
        for i,(mode, r) in enumerate(result.items()):
            y = 115+36*i
            n = round(100*r[key])
            if j == 0:
                svg.append(f'<text x="24" y="{y+14}">{mode.title()}</text>')
            svg.extend([f'<rect x="{x}" y="{y}" width="150" height="15" fill="#dee6ea"/>',
                        f'<rect x="{x}" y="{y}" width="{n*1.5}" height="15" fill="{color}"/>',
                        f'<text x="{x+158}" y="{y+14}">{n}</text>'])
    return "\n".join(svg+['</g></svg>'])+"\n"


def check_analysis(root, paired, traces):
    expected = paired["regressions"] + paired["recovered"]
    with (root/"shadow.csv").open(newline="") as stream:
        shadow_rows = list(csv.DictReader(stream))
    with (ROOT/"divergences.csv").open(newline="") as stream:
        original = list(csv.DictReader(stream))
    for table in (shadow_rows, original):
        if [int(r["seed"]) for r in table] != expected:
            raise ValueError("Analysis does not cover the discordant seeds")
    for a, b in zip(shadow_rows, original, strict=True):
        if a["step"] != b["trigger"] or not isclose(float(a["predictive_ttc"]),float(b["ttc"]),abs_tol=.0001):
            raise ValueError("Trigger mismatch")
        if traces:
            from benchmarks.experiment009.shadow import shadow
            record = shadow(root/"predictive", int(a["seed"]))
            if a != {key:str(value) for key,value in record.items()}:
                raise ValueError("Shadow replay mismatch")


def verify(root, traces=False, smoke=False):
    reference = json.loads((root/"steering/manifest.json").read_text())
    results, rows = {}, {}
    modes = MODES + (("combined",) if (root/"combined").exists() else ())
    for mode in modes:
        rows[mode], results[mode] = read(root/mode, reference, traces, smoke)
    for mode, r in results.items():
        for base in ("steering","predictive"):
            r["vs_"+base] = compare(rows[base],rows[mode])
        r["targets_met"] = (not smoke and r["clean_arrival_rate"] >= TARGETS["clean_min"]
                            and r["collision_rate"] <= TARGETS["collision_max"]
                            and r["road_departure_rate"] <= TARGETS["departure_max"]
                            and r["mean_route_completion"] >= TARGETS["completion_min"]
                            and len(r["vs_steering"]["regressions"]) <= TARGETS["regressions_max"])
        print(mode, r["clean_arrival_rate"], r["collision_rate"], r["vs_steering"])
    if not smoke:
        check_analysis(root, results["predictive"]["vs_steering"], traces)
    supported = supports_combination(results)
    if "combined" in results and not smoke and not supported:
        raise ValueError("Combination not supported")
    print("Combination supported", supported)
    return {"targets":TARGETS, "combination_supported":supported, "results":results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", default=ROOT)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--traces", action="store_true")
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    result = verify(args.root,args.traces,args.smoke)
    for name, content in [("comparison.json",json.dumps(result,indent=2)+"\n"),
                          ("comparison.svg",chart(result["results"]))]:
        path = args.root/name
        if args.write:
            path.write_text(content, encoding="utf8")
        elif args.root == ROOT or path.exists():
            if path.read_text(encoding="utf8") != content:
                raise ValueError(f"Unexpected {name}")
