# MetaDrive driving prototype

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
| Test | 2000–2049 | Final held-out comparison |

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

The smoke and main runs start from their own seeded initial weights. Each training scenario cycle shuffles the 200 training seeds with a seeded generator. `training.json` records the model architecture, hyperparameters, parameter count, runtime, throughput, simulation configuration, and dependency versions. `train.monitor.csv` records per-episode training outcomes, and `progress.csv` contains PPO update metrics. `checkpoints/` holds periodic snapshots, and `final.zip` contains the final updated policy. Validation ranks candidates by success, then lower collision rate, route completion, and reward. An exact tie favors the final or latest periodic checkpoint.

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
