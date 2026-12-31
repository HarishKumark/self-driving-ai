# Experiment 008 — Predictive collision avoidance

MetaDrive 0.5 simulation only. Every run starts from the same seed-42 BC-E checkpoint
(SHA-256 `77341de7e81ca49f4741cbfb60a6f409a8e87a703aab9062f36accf36e31a847`).
The runner uses deterministic CPU inference, the checkpoint's existing observation
mask and the original reward, termination and episode evaluation code. No training.

## Development results

Each row covers the same 100 scenarios. Every arrival was clean, no episode
timed out and frozen 005 had one overlapping crash and departure (1110).

| Mode | Clean | Crash | Departure | Mean route | Mean reward | Steps/s | Seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Frozen 005](frozen/episodes.csv) | 73 | 21 | 7 | 84.86% | 315.26 | 126.17 | 314.2 |
| [Preview steering only](steering/episodes.csv) | 79 | 20 | 1 | 88.79% | 335.41 | 126.28 | 334.2 |
| [Extra braking and curve speed only](braking/episodes.csv) | 68 | 20 | 12 | 80.98% | 299.60 | 126.02 | 303.7 |
| [Full 007](full/episodes.csv) | 78 | 20 | 2 | 87.67% | 330.05 | 126.76 | 332.3 |
| [Preview steering plus predictive brake](predictive/episodes.csv) | 83 | 16 | 1 | 91.04% | 348.21 | 168.88 | 266.6 |

The predictive brake was active for 386 of 45,029 decisions. It changed the
pedal 384 times across 48 drives. The only road departure was seed 1110.

### Paired changes

A recovery changes a failed route to a clean arrival. A regression changes
a clean arrival to a failure. All predictive regressions were crashes.

| Candidate vs reference | Recovered seeds | Regression seeds |
| --- | --- | --- |
| Steering vs frozen | 1119, 1129, 1162, 1166, 1170, 1176, 1181 | 1117 |
| Braking vs frozen | 1150 | 1104, 1112, 1127, 1171, 1193, 1195 |
| Full vs frozen | 1119, 1129, 1150, 1162, 1166, 1170, 1176, 1181 | 1112, 1127, 1193 |
| Predictive vs frozen | 1107, 1108, 1109, 1119, 1129, 1159, 1162, 1166, 1170, 1173, 1176, 1181, 1182, 1185, 1197 | 1100, 1127, 1134, 1155, 1158 |
| Predictive vs steering | 1107, 1108, 1109, 1117, 1159, 1173, 1182, 1185, 1197 | 1100, 1127, 1134, 1155, 1158 |
| Predictive vs full | 1107, 1108, 1109, 1112, 1159, 1173, 1182, 1185, 1193, 1197 | 1100, 1134, 1150, 1155, 1158 |

The direct brake comparison against steering alone yielded nine gains and five
losses (two-sided exact McNemar p = 0.424). Against full 007 the split was
ten and five (p = 0.302). These exploratory comparisons reuse development
data. Keep predictive assistance optional. Review the five new crashes against
steering alone before freezing a candidate for fresh scenarios.

## Protocol

Use all 100 **development** seeds 1100–1199 in ascending order in a fresh process
per mode. This local split is disjoint from training, validation, historical test
and the completed 3000–3099 evaluation. The predictive rule was developed after
inspecting these scenarios. Results here cannot establish generalization.

| Mode | Steering | Pedal before prediction |
| --- | --- | --- |
| frozen | 005 | 005 |
| steering | 007 | 005 |
| braking | 005 | 007 |
| full | 007 | 007 |
| predictive | 007 | 005 |

005 includes both lane feedback and the original speed limiter. 007 computes
steering and pedal independently from that same pair of commands. Its pedal
changes include curve speed, near-field path and flank checks. Both 007 channels
use privileged simulator lane geometry. Matched seeds fix initial scenarios,
although traffic can react differently to each trajectory.

## Trace interpretation

Each local NPZ contains one row per decision except the variable-length traffic table.
All controls are [steering, throttle/brake]. At decision t, `state` contains speed
(m/s), lateral displacement (m) and ego minus lane heading (rad). `lidar` contains
240 normalized ranges (50 m scale). `neural` is the deterministic policy output,
`assisted` the 005 command and `requested` the selected controller command.
`applied`, `progress`, `crash`, `crash_vehicle`, `on_lane` and `out_of_road` describe
the resulting simulator step. A clean arrival requires destination success without
any crash or road departure. A collision episode counts once regardless of impacts.
The simulator's road-departure flag can occur while on_lane remains true.

The episode CSV counts decisions changed by 005 relative to neural output
(`base_steps`), then steering and pedal differences relative to 005. Counts can
overlap and measure changed commands, not distinct maneuvers.

**Diagnostics only.** The `traffic` table records zero-based decision index,
relative forward/left position (m), relative forward/left velocity (m/s) and
predicted overlap time (s) for each vehicle in MetaDrive's lidar candidate set.
Positions and velocities come from simulator objects, including potentially occluded
vehicles. Neither the policy nor the braking rule receives this table.
The diagnostic extrapolates constant relative velocity in the current ego frame
and intersects the time intervals satisfying |x| ≤ 4.6 m and |y| ≤ 2 m over
two seconds. Infinity denotes no predicted overlap. The box approximates two
vehicles and ignores rotation, acceleration and road curvature. Nearby objects
have no persistent IDs in the trace. A warning can involve a different vehicle
than the eventual collision.

The diagnostic report counts decisions from the earliest warning in the last
20 steps through the first vehicle crash step, inclusive (0.1 s each). This is
a windowed warning measure, not an exact impact timestamp. It also counts clean
episodes with at least one predicted overlap anywhere along the drive.

## Why test crossing traffic?

In the four initial comparisons, preview steering with the 005 pedal produced
79 clean arrivals, one more than full 007. Both had 20 vehicle crashes.
Braking and curve speed control alone increased departures from 7 to 12.
We therefore kept preview steering and the 005 pedal as the reference for
an optional crossing-traffic brake.

On steering-only drives, the simulator diagnostic predicted an overlap during
the last two seconds of every vehicle crash (median lead 1.85 s). It also
predicted at least one overlap on 27 of 79 clean drives. A warning is evidence
of possible conflict, not proof that braking will help. For example, on full
007 seed 1108, eight decisions before the crash the nearest candidate was
about 7.2 m ahead and 8.4 m left, moving laterally at −8.0 m/s relative to ego.
On 1112 the nearest candidate was behind ego. A forward brake cannot address
every approach.

### Optional predictive mode

The new brake uses only the current ego speed and lidar history. It clusters
adjacent forward-half scans within 25 m, requiring two returns and splitting
at range jumps over 1.5 m. Each cluster midpoint is matched to the nearest
midpoint 0.2 s earlier after estimating ego translation. A crossing candidate
must be at least 2 m forward and 1.5 m off axis, closing longitudinally faster
than 1 m/s, moving inward at 2–13 m/s laterally and within 10 m/s of stationary
world speed on the longitudinal axis. The same box calculation now uses
estimated surface motion. If estimated overlap is within 1.25 s and ego speed
exceeds 2 m/s, apply full braking for four decisions, refreshed on a new trigger.

The predictor leaves 007 steering intact and otherwise uses the 005 pedal.
The hybrid still depends on simulator lane geometry for steering. The brake
does not compensate for ego rotation, track vehicle identities or model what
other drivers will do. Occlusion, turning and shifting visible surfaces can
distort velocity estimates. Replay of steering-only scans activated the brake
during the last two seconds of 16 of 20 vehicle crashes. Only a live run can
measure whether those interventions prevent collisions.

Predictive traces add `lidar_ttc` (seconds or infinity) and `brake` (including
held decisions). The active count may exceed the number of pedal changes if
005 already requested full braking. [Diagnostics](diagnostics.json) includes
warning leads, clean routes with warnings and affected seeds.

## Reproduction

From the repository root with the existing Windows Python 3.12 CPU environment
and local checkpoint at `results/matched/frozen/final.zip`, use fresh directories.
The hashed checkpoint can also be supplied via `--checkpoint`. The repository
excludes model weights and raw NPZ files.

```powershell
$py = '.\.venv-ppo-win\Scripts\python.exe'
& $py -B -m unittest discover -s tests
& $py -B -m benchmarks.experiment008.verify

$run = "results/008-$(Get-Date -Format yyyyMMdd-HHmmss)"
$smoke = "$run-smoke"
foreach ($mode in 'frozen','steering','braking','full','predictive') {
    & $py -B -m src.experiment008 $smoke $mode --smoke
    if ($LASTEXITCODE) { throw $mode }
}
& $py -B -m benchmarks.experiment008.verify $smoke --smoke --traces
foreach ($mode in 'frozen','steering','braking','full') {
    & $py -B -m src.experiment008 $run $mode
    if ($LASTEXITCODE) { throw $mode }
}
& $py -B -m benchmarks.experiment008.verify $run --initial --traces
& $py -B -m benchmarks.experiment008.diagnose $run --initial
& $py -B -m src.experiment008 $run predictive
& $py -B -m benchmarks.experiment008.diagnose $run
& $py -B -m benchmarks.experiment008.verify $run --traces --compare-smoke $smoke
```

Smoke runs repeat seeds 1100 and 1101. Verification compares each saved array
with the corresponding full run, sorting traffic records within each decision.
The original four runs recorded MetaDrive set iteration order. The final runner
sorts those records before saving. Raw file hashes identify each archived run
and can vary across reruns even when controls and outcomes agree.

Each mode has a manifest with the Git base HEAD, source file hashes including
uncommitted runner code, checkpoint, environment, versions, seeds, aggregate
metrics and timing. The first four runs used the initial runner before the
predictive branch and deterministic traffic ordering were added. Timings include
episode execution and telemetry writes, excluding model load. The first four
processes ran concurrently and the predictive process ran separately, so their
throughputs do not measure relative controller cost.
