# Experiment 006 ? Hybrid failure analysis

The frozen seed-42 BC-E model with both assists reproduced all fields of all 50 [validation episodes](../matched/validation/42-both.csv) in order. Runtime was 127.9 seconds excluding imports. The controller and simulator code were unchanged from 1943677. This run used no historical or final scenarios.

40 clean arrivals and 10 distinct failures were observed.

| Terminal flags | Seeds |
|---|---|
| Continuous white line and departure | 1003, 1007, 1015, 1030, 1034, 1043 |
| Continuous white line, sidewalk crash and departure | 1013 |
| Vehicle crash | 1000, 1014, 1032 |

All seven departures still had on_lane true. MetaDrive can flag a continuous line even when the vehicle remains assigned to a lane. Investigate vehicle footprint and boundary clearance through turns before changing steering gains. Keep the original departure criteria.

Immediately before vehicle contact the speed limiter reported forward gaps of 18.87 m, 50 m and 50 m respectively. The 50 m value means no qualifying return in the controller's forward corridor. These readings cannot determine impact direction or fault. Check surrounding traffic positions before attributing failures to braking. These validation counts cannot classify the 18 held-out collision episodes.

[Windows](windows.csv) contains the last ten decisions per failure (one second). Speed, forward gap, lateral offset and heading are sampled before the action. Requested controls include assistance. Applied controls and flags come from that transition. Geometry is diagnostic only. [Manifest](manifest.json) identifies the checkpoint and settings.

Run from the project root with the original local ZIP and a new output path.

~~~powershell
.\.venv-ppo-win\Scripts\python.exe -B -m src.experiment006 results/exp006-repeat
~~~

The runner checks the checkpoint digest and requires exact episode CSV values before saving. Replaying failures alone changed numerical results at seed 1003, so retain the full validation order. Exact floating-point reproduction may vary across platforms.
