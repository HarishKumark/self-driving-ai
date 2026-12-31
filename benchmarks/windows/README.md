# Four-controller benchmark

[Comparison chart](comparison.svg) · [IDM](idm/summary.json) · [Independent](independent/summary.json) · [Scratch PPO](ppo/summary.json) · [Imitation + PPO](imitation/ppo/summary.json)

Each controller drove the same 50 MetaDrive test scenarios (2000–2049) once on Windows. Each summary has an adjacent episodes.csv with one row per scenario. Collision and road departure can occur in the same episode. Route completion measures average progress, while success counts arrivals.

IDM uses MetaDrive's internal driver. The independent controller reads simulator lane geometry and vehicle pose alongside lidar. The neural policies receive the 259-value observation vector, including route cues and lidar. These differences affect comparisons between controllers.

Scratch PPO used 65,536 training decisions and a checkpoint selected on validation. The other model started from IDM imitation weights and received 8,192 PPO decisions. Both PPO runs used training seed 42. The different training budgets and initial weights prevent attributing differences to imitation alone. The 50 scenarios measure driving variation for these checkpoints. Stability across training seeds remains untested.

Use training seeds 0–199 for demonstrations and learning, and validation seeds 1000–1009 for tuning. Reserve the test split for reporting frozen choices. These scenarios have been evaluated previously.

## Reproduce with local checkpoints

Use Windows Python 3.12 and the repository root. The [lock file](../../requirements-win.lock) records installed versions. The simulator needs MetaDrive 0.5.0 assets. Model files are local and excluded from Git. Verify checkpoint hashes against the summaries before comparing runs. Choose a fresh output directory.

```powershell
uv venv --python 3.12 .venv-benchmark
$python = ".\.venv-benchmark\Scripts\python.exe"
uv pip install --python $python --index https://download.pytorch.org/whl/cpu --index-strategy unsafe-first-match -r requirements-win.lock
$run = "results/benchmark-$(Get-Date -Format yyyyMMdd-HHmmss)"
& $python -B -m src.evaluate --split test --policy all --checkpoint models/ppo-main/checkpoints/ppo_65536_steps.zip --output $run
& $python -B -m src.evaluate --split test --policy ppo --checkpoint models/imitation-ppo/final.zip --output "$run/imitation"
& $python -B -m src.chart "$run/idm/summary.json" "$run/independent/summary.json" "$run/ppo/summary.json" "$run/imitation/ppo/summary.json" --labels IDM Independent "Scratch PPO" "Imitation + PPO" --output "$run/comparison.svg"
```
