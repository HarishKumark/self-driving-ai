# Matched MetaDrive benchmark

## Held-out results

The frozen hybrid achieved 10 more clean arrivals than IDM on these 100 matched scenarios. The exact paired comparison does not establish a difference at the two-sided 5% level. The historical IDM benchmark was not used.

| Metric | [Hybrid](final/ppo/summary.json) | [IDM](final/idm/summary.json) | [Independent](final/independent/summary.json) |
|---|---:|---:|---:|
| Destination arrivals | 71 | 61 | 49 |
| Clean arrivals | 71 | 61 | 49 |
| Collision episode rate | 18% | 29% | 15% |
| Road departure rate | 11% | 11% | 36% |
| Horizon episodes | 0 | 0 | 0 |
| Mean route completion | 81.18% | 76.98% | 69.14% |
| Mean absolute lateral offset (m) | 0.145 | 0.097 | 0.208 |
| Mean reward | 306.71 | 295.39 | 261.35 |
| Simulator steps | 38,922 | 36,073 | 28,293 |
| Steps per second | 171.54 | 162.04 | 149.45 |
| Evaluation seconds | 226.90 | 222.62 | 189.32 |

Both controllers arrived cleanly on 54 scenarios, only the hybrid on 17, only IDM on 7 and neither on 22. The two-sided exact paired p-value is 0.0639. The audit also prints a normal approximation interval. With only 24 discordant pairs that approximation can disagree with the exact test. We use the exact test for the conclusion.

Both recorded collisions on 13 scenarios, only the hybrid on 5 and only IDM on 16. One IDM episode recorded both a collision and a departure. The hybrid's 18 collision episodes and 11 departures were distinct. IDM had the smallest mean lateral offset. Offset is measured from the current lane centre and averaged first within each drive and then across drives.

Inspect the per-seed CSVs for [hybrid](final/ppo/episodes.csv), [IDM](final/idm/episodes.csv) and [independent](final/independent/episodes.csv).

## Validation and selection

The 50 validation scenarios used seeds 1000-1049. Each row gives counts out of 50. All assistance variants used the same seed-42 BC-E checkpoint. Only the unassisted network was repeated across training seeds.

| Controller | Arrivals | Clean | Crash episodes | Departures | Mean completion |
|---|---:|---:|---:|---:|---:|
| IDM | 33 | 33 | 7 | 10 | 78.19% |
| Independent | 18 | 18 | 6 | 26 | 58.90% |
| BC-E 42 | 8 | 8 | 9 | 33 | 56.84% |
| BC-E 42 speed | 12 | 12 | 4 | 34 | 60.00% |
| BC-E 42 lane | 33 | 33 | 12 | 5 | 83.60% |
| BC-E 42 both | 40 | 40 | 4 | 7 | 87.56% |
| BC-E 43 | 1 | 1 | 1 | 48 | 24.79% |
| BC-E 44 | 10 | 9 | 8 | 33 | 52.16% |

The three unassisted training runs used 169,452 IDM examples, the same balanced sampling, masked previous controls, a 64 by 64 MLP and 10,000 CPU updates of 128 examples each. [Training metadata](training.json) records the source hashes, accepted training seeds, checkpoint hashes and runtimes. Seed 42 was originally trained in a modified working tree, so its commit alone does not identify all training code.

The [selection manifest](selection.json) records validation summaries and the ranking used to select the BC-E configuration. Clean arrivals ranked first. The selected checkpoint and both assistance flags were frozen before testing. IDM and the independent controller were comparison baselines. The historical 2000-2049 split is excluded. Validation was used repeatedly during development and cannot establish superiority.

## Protocol and limitations

- The 100 final scenario seeds were 3000-3099. The first hybrid evaluation was interrupted. All 63 saved rows matched the corresponding rows of the complete rerun exactly. Only the complete run counts. The baselines were run after the hybrid result was known using unchanged simulator and controller code from commit `463d5e4365a051677f438f1df93c91799ce8fd0a`.
- A destination arrival uses MetaDrive's terminal `arrive_dest`. A clean arrival additionally requires no step flagged `crash` or `out_of_road`. Each flag counts at most once per episode. Counts can overlap. These records cannot identify individual impacts, severity, fault or near misses.
- The primary comparison uses the clean arrival indicator paired by seed. The two-sided exact McNemar test uses the discordant pairs under equal win probabilities. The approximate 95% interval uses the mean paired difference plus or minus 1.96 sample standard errors. Other metrics are descriptive. The comparison is retrospective and assumes independent scenarios for inference.
- Matching fixes map generation, traffic settings and initial scenario seeds. Other vehicles can respond differently as the controllers take different actions. IDM uses MetaDrive's built-in policy. The independent controller uses simulator route geometry and vehicle position. The hybrid adds programmed lane feedback and a speed limiter using lidar and simulator speed to the learned policy. The results describe the complete systems in this simulator.
- Treat these seeds as a completed benchmark. Use fresh held-out scenarios for future claims. Runtime and throughput depend on hardware and concurrent jobs.

## Audit and reproduce

Run from the repository root. The audit needs only Python 3.12 and the files here. It checks all eight validation tables and all three final tables, then prints paired results. The evaluator uses the repository's locked Windows environment. Choose a fresh output directory for each repeat.

```powershell
python -m benchmarks.matched.verify
$py = ".\.venv-ppo-win\Scripts\python.exe"
& $py -B -m benchmarks.matched.run idm results/reproduction
& $py -B -m benchmarks.matched.run independent results/reproduction
& $py -B -m benchmarks.matched.run hybrid results/reproduction --checkpoint results/matched/frozen/final.zip
```

The hybrid command requires the original local ZIP matching the SHA-256 in the manifest. Model weights and demonstration archives are excluded from Git. The audit and the two baselines do not require that ZIP. The `ppo` folder identifies the checkpoint loader for the behavioural cloning policy. No PPO fine-tuning was performed.
