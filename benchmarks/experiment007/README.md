# Experiment 007 — Lane preview and close-range lidar

Keep the existing default. Clean arrivals increased on validation, but collision episodes also increased.

| Metric on seeds 1000–1049 | Frozen hybrid | Preview |
|---|---:|---:|
| Destination arrivals | 40 | 44 |
| Clean arrivals | 40 | 44 |
| Collision episodes | 4 | 6 |
| Road departures | 7 | 0 |
| Horizon episodes | 0 | 0 |
| Mean route completion | 87.56% | 94.26% |
| Mean absolute lateral offset | 0.162 m | 0.099 m |
| Mean reward | 326.25 | 363.24 |

All seven former departures became clean arrivals. Seeds 1009, 1029 and 1048 changed from clean arrivals to crashes. Seeds 1000, 1014 and 1032 remained crashes. The baseline had one overlapping crash and departure. The paired clean arrival difference is exploratory because these validation scenarios informed the design.

The deterministic CPU runner uses the same seed-42 BC-E checkpoint and both original assists. It blends 35% of the assisted steering with 65% geometry-based steering using lateral error, heading error and the change in lane heading over 0.6 seconds (minimum 3 m). This uses privileged simulator geometry outside the network. It also limits speed in curves and adds near-field lidar braking. The changes were tested together, so individual effects are unknown. No training or held-out evaluation occurred.

In all six crashes the final pre-action lidar scan included a return within 2.5 m longitudinally and 1.45 m laterally. Five episodes had only one such decision and one had two. Five final scans had no qualifying return in the projected forward corridor (50 m sentinel). These checks cannot identify fault or impact direction. Next isolate the steering change and measure relative motion earlier in the approach.

[Episode data](episodes.csv) records the minimum and last projected gap, flank counts and counts of pedal reductions beyond the original assistance. [Summary](summary.json) includes checkpoint and runner hashes, dependencies and timing (137.76 seconds, 165.45 steps/s). The base repository revision was 1943677 with the local Experiment 006 and 007 additions.

Run the audit from the repository root. The second command requires the local frozen ZIP and a fresh directory.

~~~powershell
python -B -m benchmarks.experiment007.verify
.\.venv-ppo-win\Scripts\python.exe -B -m src.experiment007 results/exp007-repeat
~~~
