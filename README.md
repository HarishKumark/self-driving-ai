# MetaDrive driving prototype

[Matched benchmark results and reproducibility files](benchmarks/matched/README.md) cover 50 validation scenarios and 100 held-out scenarios.

## Experiment 005 ? Lane keeping and collision avoidance

Add `--lane-assist` to a `--policy ppo` evaluation or replay to test hybrid steering. The controller adds 0.8 times the centred lateral input (index 8) and 2.4 times the centred heading input (index 2) to the neural steering request, then clips to the actuator range. The checkpoint controls the pedal unless speed assistance is enabled.

Add `--speed-assist` to limit the pedal using simulator speed and the independent controller?s forward lidar corridor (?12 degrees and ?1.6 m). The limiter uses a 4 m standstill gap and 1.7 s following time. It requests full braking within 3 m plus 0.1 s of travel and estimated braking distance at 6 m/s?. These are simulation assumptions. Crossing traffic and side impacts can fall outside the corridor. Both assists run after neural inference and are recorded in the summary. Omit both flags to evaluate the learned policy alone.

Run the paired validation on Windows PowerShell using fresh output directories.

```powershell
$run = "results/exp005-$(Get-Date -Format yyyyMMdd-HHmmss)"
$common = @("--policy", "ppo", "--checkpoint", "results/exp004-win-42/BC-E/final.zip", "--split", "validation", "--lane-assist")
.\.venv-ppo-win\Scripts\python.exe -B -m src.evaluate @common --output "$run/lane" --telemetry "$run/lane/traces"
.\.venv-ppo-win\Scripts\python.exe -B -m src.evaluate @common --speed-assist --output "$run/speed" --telemetry "$run/speed/traces"
```

Episode CSVs report mean and maximum absolute vehicle-centre displacement from the current lane centre in metres. The summary averages episode means. The current lane can switch during a drive, and those distances alone do not establish that the whole car stayed inside one lane.

## Experiment 004 · Steering and recovery

From the repository root, supply a complete Experiment 003 directory including its demonstrations, manifest, BC-D checkpoint and validation diagnostics. Use a fresh output directory and the same simulator environment. The runner verifies source hashes and training seeds, then trains three masked CPU models with the BC-D seed and 10,000 batches of 128 decisions each.

```powershell
.\.venv-ppo-win\Scripts\python.exe -B -m src.experiment004 --source results/exp003-win-42 --output results/exp004-win-42
```

BC-E samples the first three seconds of left and right offset drives with 10% probability each. Remaining decisions receive 40% for near-neutral expert steering (absolute value at most 0.01) and 20% for each turn direction. These probabilities apply across draws with replacement. BC-F uses uniform sampling and triples the steering error weight for near-neutral labels or wrong-sign predictions during the offset recovery window. BC-G combines the two changes. All three use the original throttle loss and normal-data scales.

The output manifest compares the saved BC-D baseline and new models across validation seeds 1000–1049. Positive steering turns left. The three-second lateral metric uses the simulator's current lane, which may change during a drive. Check arrival, collision and departure rates alongside steering bias. The repeated validation set supports development comparisons only.

## Experiment 003 · Behavioural cloning and lane recovery

Run from this Git checkout with the existing CPU PPO environment and matching MetaDrive assets. Use a new output path each time. The WSL example uses the Linux environment in the checkout. For a small pipeline check replace `--full` with `--smoke` and change the output path.

Windows PowerShell

```powershell
.\.venv-ppo-win\Scripts\python.exe -B -m src.experiment003 --full --seed 42 --output results/exp003-win-42
```

WSL

```bash
./.venv-ppo-wsl/bin/python -B -m src.experiment003 --full --seed 42 --output results/exp003-wsl-42
```

Full mode collects 600 IDM drives (seeds 0–199 at 0, −0.5 and +0.5 m) and validates each policy on 1000–1049. Smoke mode uses 0–2 and 1000–1001. Both use supervised learning only. BC-A and BC-C use normal drives. BC-B and BC-D pool all three folders. BC-C and BC-D mask inputs 5 and 6 during fitting and inference.

Only collision-free on-road arrivals qualify. Offset demonstrations must also return to within 0.15 m of lane centre and 0.05 radians of lane heading for ten consecutive decisions within the first 60 steps. The loader checks the collection configuration, actual spawn, seeds, array shapes, action bounds and next-observation action history.

Each 64×64 policy starts from the same seed. Adam uses a learning rate of 0.001, shared normal-data target scales and 10,000 batches of 128 uniformly sampled decisions with replacement (128 batches in smoke mode). Each masked/unmasked pair sees identical indices. A single seed measures one initialisation. Repeat with a different seed and fresh output path to assess stability.

Read `manifest.json` for configuration, hashes, accepted data, durations and validation metrics. Each variant includes `training.json`, `loss.csv`, `final.zip`, `results/ppo/` and `diagnostics/ppo/`. Throughput is simulator decisions per evaluation second including telemetry writes. Use the validation order only for model selection.

In NPZ traces, raw observations, signed lateral distance in metres and wrapped vehicle-minus-lane heading in radians have N+1 rows. Requested and applied controls at t link observation t to t+1. IDM requests use the simulator's internal raw action. Speed, reward, collision and progress describe the resulting step. Terminal flags and reason describe the episode. Geometry is diagnostic only and never appended to the 259 neural inputs.

See the [four-controller benchmark](benchmarks/windows/README.md) for the matched Windows evaluation, chart and episode data.

Simulation-only comparison of MetaDrive's built-in IDM policy and an independent lane-following controller. Day 1 uses the existing Python 3.12 environment with MetaDrive 0.5.0, Gymnasium 1.4.0, and NumPy 2.6.0. The test runner and SVG chart generator use the standard library.

## Run Day 1

From the project root on Windows:

```powershell
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -B -m src.evaluate --split validation --output results/validation
.\.venv\Scripts\python.exe -B -m src.evaluate --split test --output results/day1 --telemetry data/day1
.\.venv\Scripts\python.exe -B -m src.chart results/day1/idm/summary.json results/day1/independent/summary.json --output results/day1/comparison.svg
```

In WSL, run the same modules with the Linux virtual environment's Python executable, such as `~/projects/self-driving-ai/.venv/bin/python`, from a checkout containing the source. Use a new output directory for each run. Use `--limit 2` for a quick validation smoke test or `--policy idm` to run only one controller. The runner logs one line per episode to stderr and saves CSV and JSON outputs. Generated telemetry, model files, and results are ignored by Git.

## Environment and scenarios

The shared configuration in [src/scenarios.py](src/scenarios.py) uses one ego vehicle, a procedural map with three generated blocks, seeded triggered traffic at density 0.10, seeded spawn-lane selection, and no accident scenes. The simulator advances five 0.02-second physics steps per control decision. The horizon is 1,000 decisions. The runner ends an episode when MetaDrive returns termination or truncation. Evaluation runs headless.

| Split | Inclusive seeds | Purpose |
| --- | --- | --- |
| Train | 0–199 | PPO rollouts |
| Validation | 1000–1009 | Controller checks and future checkpoint selection |
| Test | 2000–2049 | Historical benchmark |
| Completed held-out benchmark | 3000-3099 | Frozen hybrid, IDM and independent controller. Excluded from the general CLI. |

Each policy runs once on every seed in the selected split in ascending order. Seeds reproduce the scenario inputs with the pinned simulation stack. Physics results can vary across operating systems, so compare policies on a single platform. The run summary records the platform, versions, controller settings, seed list, scenario configuration, and elapsed evaluation time.

## Observation and action spaces

The default MetaDrive lidar state observation is a float32 `Box(0, 1, (259,))`.

| Zero-based indices | Contents |
| --- | --- |
| 0–8 | Distances to left and right road edges, lane heading difference, speed, current steering, previous steering and throttle/brake, yaw magnitude, and lateral lane position |
| 9–18 | Two five-value route checkpoint descriptors covering relative position, radius, turning direction, and angle |
| 19–258 | 240 normalized lidar ranges up to 50 m. Ray zero points forward and the rays proceed counterclockwise from above. A value of 1 represents maximum range. |

The float32 action space is `Box(-1, 1, (2,))` in steering and throttle/brake order. Positive steering turns left. Positive throttle/brake commands throttle and negative commands braking with the default reverse-disabled vehicle. IDM generates its own action inside MetaDrive. For both policies the recorder reads `info["steering"]` and `info["acceleration"]` after each step. The latter is the normalized throttle/brake actuator value.

The independent controller follows a lookahead point on the route's lane geometry and regulates speed using heading error and forward lidar clearance. It uses simulator route geometry and ego pose in addition to lidar. PPO is planned to use MetaDrive's observation vector.

## Reward and metrics

The default per-step reward is the signed lane-longitudinal displacement in meters plus 0.1 times the speed fraction of the vehicle's maximum speed, with MetaDrive's road direction sign applied to both terms. The lateral scaling factor is disabled. The first applicable event replaces the per-step reward in this order.

| Event | Replacement reward |
| --- | ---: |
| Arrive at destination | +10 |
| Out of road | −5 |
| Vehicle collision | −5 |
| Object collision | −5 |
| Sidewalk collision | 0 |

The evaluator sums the reward returned by `env.step`. Collision rate is the fraction of episodes with any step reporting a vehicle, object, building, pedestrian, or sidewalk crash. Route completion is the mean final simulator-reported progress fraction. Success is the fraction of episodes with `arrive_dest` on the last step. Episode CSVs also record out-of-road and horizon events, which can overlap with collisions.

## Output layout

- `results/<run>/<policy>/episodes.csv` contains one row per seed.
- `results/<run>/<policy>/summary.json` contains aggregate metrics and run metadata.
- `results/<run>/comparison.svg` compares collision rate, route completion, reward, and success rate.
- `data/<run>/<policy>/<seed>.npz` contains observations, applied controls, rewards, progress, collisions, and speed in meters per second. For N steps, observations have N + 1 rows. Row t is the policy input for step t, and row t + 1 is its resulting observation.

## Run Day 2

Use [requirements-ppo.txt](requirements-ppo.txt) to install the pinned CPU stack in separate virtual environments. The commands below run from the project root. Adjust the existing Linux Python path for your WSL checkout. If the separate MetaDrive installation lacks assets, link the matching 0.5.0 assets from the existing installation. Both environments use the same model and simulator package versions.

```bash
sim_venv=~/projects/self-driving-ai/.venv
ppo_venv=~/projects/self-driving-ai/.venv-ppo
uv venv --python "$sim_venv/bin/python" "$ppo_venv"
uv pip install --python "$ppo_venv/bin/python" --index https://download.pytorch.org/whl/cpu --index-strategy unsafe-first-match -r requirements-ppo.txt
ln -s "$sim_venv/lib/python3.12/site-packages/metadrive/assets" "$ppo_venv/lib/python3.12/site-packages/metadrive/assets"
"$ppo_venv/bin/python" -B -m unittest discover -s tests -v
"$ppo_venv/bin/python" -B -m src.train --output models/ppo-smoke --steps 4096 --checkpoint-every 2048 --seed 42
"$ppo_venv/bin/python" -B -m src.train --output models/ppo-main --steps 65536 --checkpoint-every 16384 --seed 42
"$ppo_venv/bin/python" -B -m src.select_checkpoint --run models/ppo-main --output results/ppo-validation
checkpoint=$("$ppo_venv/bin/python" -c 'import json; print(json.load(open("results/ppo-validation/selection.json"))["selected"]["checkpoint"])')
"$ppo_venv/bin/python" -B -m src.evaluate --policy all --checkpoint "$checkpoint" --split test --output results/day2 --telemetry data/day2
"$ppo_venv/bin/python" -B -m src.chart results/day2/{idm,independent,ppo}/summary.json --output results/day2/comparison.svg
```

The smoke and main runs start from their own seeded initial weights. Each training scenario cycle shuffles the 200 training seeds with a seeded generator. `training.json` records the model architecture, hyperparameters, parameter count, runtime, throughput, simulation configuration, and dependency versions. `train.monitor.csv` records per-episode training outcomes, and `progress.csv` contains PPO update metrics. `checkpoints/` holds periodic snapshots, and `final.zip` contains the final updated policy. Validation prioritises collision-free on-road arrival, then mean progress, fewer road departures, fewer collisions, arrival rate and mean reward. An exact tie favors the final or latest periodic checkpoint.

For the native Windows replay, use a checkpoint from the validation selection. The example starts the model on seed 1002. The window shows the autonomous replay and the evaluator saves a rendered frame and episode metrics. Use a fresh output directory for each replay.

```powershell
uv venv --python .\.venv\Scripts\python.exe .venv-ppo-win
uv pip install --python .\.venv-ppo-win\Scripts\python.exe --index https://download.pytorch.org/whl/cpu --index-strategy unsafe-first-match -r requirements-ppo.txt
New-Item -ItemType Junction -Path .venv-ppo-win\Lib\site-packages\metadrive\assets -Target (Resolve-Path .venv\Lib\site-packages\metadrive\assets)
$checkpoint = (Get-Content results/ppo-validation/selection.json -Raw | ConvertFrom-Json).selected.checkpoint
.\.venv-ppo-win\Scripts\python.exe -B -m src.evaluate --policy ppo --checkpoint $checkpoint --split validation --seed 1002 --render --output results/ppo-demo
```

## Learn from IDM demonstrations

Collect applied controls on training seeds, then fit a policy by imitation. The trainer skips failed or collision episodes and pairs each observation with the control applied on that step. It saves a PPO-compatible checkpoint, a per-epoch loss CSV, and the training settings. The checkpoint contains a trained steering and throttle policy. PPO reinforcement learning is a separate phase.

```powershell
$expertRun = "data/expert-$(Get-Date -Format yyyyMMdd-HHmmss)"
.\.venv-ppo-win\Scripts\python.exe -B -m src.evaluate --policy idm --split train --limit 5 --output "$expertRun/results" --telemetry "$expertRun"
.\.venv-ppo-win\Scripts\python.exe -B -m src.imitate --expert $expertRun --output models/ppo-imitation
.\.venv-ppo-win\Scripts\python.exe -B -m src.evaluate --policy ppo --checkpoint models/ppo-imitation/final.zip --split validation --seed 1002 --render --output "results/imitation-replay-$(Get-Date -Format yyyyMMdd-HHmmss)"
```

To start a new PPO run with the imitation policy weights, use `--initialize-from`. PPO creates a fresh optimizer and timestep counter.

```powershell
.\.venv-ppo-win\Scripts\python.exe -B -m src.train --initialize-from models/ppo-imitation/final.zip --steps 8192 --checkpoint-every 4096 --output models/imitation-ppo
.\.venv-ppo-win\Scripts\python.exe -B -m src.evaluate --policy ppo --checkpoint models/imitation-ppo/final.zip --split validation --output results/imitation-ppo-validation
```

To record a lane recovery example, use `--spawn-lateral 0.5` on an IDM training run. This starts the car half a meter to the right of the lane center. Use a negative offset to start on the left.

```powershell
$recovery = "data/recovery-$(Get-Date -Format yyyyMMdd-HHmmss)"
.\.venv\Scripts\python.exe -B -m src.evaluate --policy idm --split train --seed 0 --spawn-lateral 0.5 --render --output "$recovery/results" --telemetry "$recovery"
```

Repeat `--expert` when training to combine normal IDM drives with recovery recordings. A seed can appear in multiple folders when its starting offset differs. The training manifest records how many usable decisions came from each folder.

For a comparison without previous steering and pedal inputs, add `--mask-previous-controls` to `src.imitate`. This sets those two input features to their normalized neutral value of 0.5 during training. The checkpoint carries the setting, and evaluation and PPO initialized from that checkpoint apply the same mask automatically.

[Experiment 006 — Hybrid validation failure analysis](benchmarks/experiment006/README.md)

[Experiment 007 — Lane preview and close-range lidar](benchmarks/experiment007/README.md)
