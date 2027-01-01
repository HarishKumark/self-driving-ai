# Experiment 009 — Robust predictive collision avoidance

MetaDrive simulation only. All modes use the frozen seed-42 BC-E network,
005 lane and speed feedback and 007 preview steering. This experiment changes
only the optional crossing brake. The standard evaluation commands and
Experiments 005, 007 and 008 are unchanged.

## Results on development seeds 1100-1199

![Matched comparison of clean, crash and departure counts](comparison.svg)

Both reference reruns reproduced all 100 published episode rows per mode,
excluding the raw trace checksum. The two isolated changes failed to improve
008. We kept the default unchanged. No combined or held-out run was performed.

| Mode | Clean | Crash | Depart | Mean route | Timeout | Speed m/s | Pedal changes | Affected routes | Seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Steering](steering/episodes.csv) | 79% | 20% | 1% | 88.79% | 0% | 7.45 | 0% | 0 | 340.9 |
| [Original 008](predictive/episodes.csv) | 83% | 16% | 1% | 91.04% | 0% | 7.24 | 384/45029 (0.853%) | 48 | 361.4 |
| [Rotation](rotation/episodes.csv) | 82% | 17% | 1% | 89.71% | 0% | 7.22 | 404/44319 (0.912%) | 51 | 354.4 |
| [Association](association/episodes.csv) | 83% | 16% | 1% | 91.03% | 0% | 7.23 | 401/45086 (0.889%) | 51 | 360.1 |

**Targets.** No candidate met all five fixed requirements. Both changes met
the 1% departure ceiling. Only association reached 91% mean completion among
the changes. Neither reached 85% clean arrivals, at most 12% collisions or
at most two regressions versus steering.

**Paired outcomes.** Versus steering, both 008 and association recovered
1107, 1108, 1109, 1117, 1159, 1173, 1182, 1185 and 1197. Both introduced
crashes on 1100, 1127, 1134, 1155 and 1158. Rotation recovered 1107, 1108,
1109, 1140, 1150, 1159, 1165, 1173, 1178 and 1197. Its seven regressions
include the same five plus 1176 and 1186.

Relative to 008, rotation recovered four routes (1140, 1150, 1165, 1178)
and lost five (1117, 1176, 1182, 1185, 1186). Association changed braking
frequency but no clean outcome. Neither isolated change improved clean
arrivals or reduced collisions, so the combination rule was not satisfied.

**Interpretation.** On 1117, compensating a -0.164 rad turn changed estimated
lateral velocity from +4.14 to -1.34 m/s, closer to the nearest simulator
centre at -0.84 m/s. The trigger disappeared and the live run eventually
crashed. On four of the original five regressions the turn magnitude was
below 0.0022 rad at the first trigger. Association retained all five initial
matches. Rotation removed the first trigger on 1134 without recovering the
route. These observations do not identify the impact vehicle or establish
causality. Development seeds were reused and only one training seed was tested.

Next isolate braking onset, strength and release on the same steering base.
Measure where braking places ego relative to crossing traffic, including
unnecessary stops and new crashes, before considering a fresh evaluation.

## Design

The [pre-implementation analysis](failure-analysis.md) reviews the five
regressions and nine recoveries from 008. [First intervention data](divergences.csv)
uses existing 008 traces. [Shadow replay](shadow.csv) evaluates the original
trigger on the rerun 008 trajectory, keeping the observations identical for
each estimate. This distinguishes a change in motion estimation from the
effects of altered driving and traffic response later in a live run.

| Mode | Steering | Crossing brake |
| --- | --- | --- |
| steering | Preview | Disabled |
| predictive | Preview | Original 008, with parallel estimate checked at every decision |
| rotation | Preview | Rotate old offsets into the current frame, original matching |
| association | Preview | Original axes, gated one-to-one matching |
| combined | Preview | Both changes, subject to the predeclared evaluation rule |

**Inputs.** The controller clusters 240 simulated lidar ranges and uses ego
speed. The rotation option also reads simulator ego heading directly because
the observation's yaw-rate feature has no turn direction. Rotation applies
R(−Δheading) to offsets from 0.2 s ago. Subtracting the rotated offsets from
current offsets preserves relative closing motion. Matching retains the 008
approximation of forward ego displacement as 0.2 times current speed.
It does not integrate a curved ego trajectory or compensate for sideslip.
Preview steering still uses privileged simulator lane geometry.

Association sorts all pairs by residual distance to the expected previous
location of a stationary point. The greedy assignment accepts each endpoint
once within 2.5 m. Ties use scan order. Unmatched clusters cannot trigger a
new brake. A single missed intermediate scan may still leave a match two steps
apart. There is no persistent object track. The score 1/(1+(residual/2.5)^2)
is an uncalibrated association confidence, zero for unmatched clusters.
It measures fit to a stationary-object assumption and can penalize fast traffic.
It does not change the brake threshold. The 008 crossing filters, two-second
box projection, 1.25 s trigger, speed threshold and four-decision hold remain.

**Diagnostics only.** The simulator traffic table contains candidate positions,
velocities and box overlap times. It never enters the predictor. No simulator
traffic identities are used. The predictor starts with empty history on every
reset. All controls and flags retain the [008 trace schema](../experiment008/README.md).
Each additional motion NPZ records pre-action heading in radians and one row
per current cluster, with columns in this order

1. Decision index, current cluster index and index two decisions ago (−1 if unmatched).
2. Current x and y in metres, estimated relative vx and vy in m/s (NaN if unmatched).
3. Residual in metres, association confidence and filtered TTC in seconds (infinity if absent).

The steering-only motion log records shadow estimates with no applied brake.
Active steps include the hold. Changed pedal steps exclude cases when the
base speed limiter already commanded full braking. Average speed and pedal
frequency weight decisions equally. A collision counts once per episode,
and a clean arrival excludes any crash or road departure. Regressions count
previously clean routes that now fail. Full seed lists are in [comparison.json](comparison.json).

## Reproduce on the original Windows CPU environment

Start at the repository root. No new dependency, model training or network
access is required with the existing environment and local frozen checkpoint.
The runner checks Windows, Python, dependencies, simulator config and checkpoint
against the published 008 manifest. Use a fresh output directory. Each process
runs ascending development seeds 1100–1199; smoke uses the first two.
Generated model files and raw telemetry are excluded from Git.

```powershell
$py = '.\.venv-ppo-win\Scripts\python.exe'
& $py -B -m unittest discover -s tests
foreach ($audit in 'matched','experiment007','experiment008','experiment009') {
    & $py -B -m "benchmarks.$audit.verify"
    if ($LASTEXITCODE) { throw $audit }
}

# Optional phase 1 replay from the existing 008 NPZ archive
& $py -B -m benchmarks.experiment008.verify results/008 --traces
& $py -B -m benchmarks.experiment009.analyze results/008

$run = "results/009-$(Get-Date -Format yyyyMMdd-HHmmss)"
foreach ($mode in 'steering','predictive','rotation','association') {
    & $py -B -m src.experiment009 "$run-smoke" $mode --smoke
    if ($LASTEXITCODE) { throw $mode }
}
& $py -B -m benchmarks.experiment009.verify "$run-smoke" --smoke --traces
if ($LASTEXITCODE) { throw 'Smoke audit failed' }
foreach ($mode in 'steering','predictive','rotation','association') {
    & $py -B -m src.experiment009 $run $mode
    if ($LASTEXITCODE) { throw $mode }
}
& $py -B -m benchmarks.experiment009.shadow $run
& $py -B -m benchmarks.experiment009.verify $run --traces --write
```

Published audits require only Python's standard library. Local trace replay
also needs NumPy. The audit checks ordered seeds, manifests, file hashes,
unchanged 008 metrics per episode, aggregate results and optional replay of
all associations, control alignment, brake decisions and telemetry counts.
Manifests record the base Git revision plus file hashes for the uncommitted
runner. Wall times include trace writes and depend on CPU contention.
The four measured jobs ran concurrently. The commands above run sequentially.
