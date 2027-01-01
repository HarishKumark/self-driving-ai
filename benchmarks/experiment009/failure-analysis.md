# Experiment 009 phase 1 — Before controller changes

Reviewed c0b38bd on a clean main. All 37 tests, three published audits and the
full local 008 telemetry audit passed. All 500 NPZ files were present. The
frozen checkpoint matches 77341de7…a847. All predictive source hashes match.
For the four earlier runs, the only differing source is experiment008.py.
The original local results/008/original.py matches their 78223574…5043 hash.

[First interventions](divergences.csv) compares all five regressions and nine
recoveries. Indices start at zero, steps span 0.1 s, positions are metres,
velocities m/s and headings radians. The trigger is the first 008 brake,
first_change compares against the 005 pedal on that same trajectory. Crash
step belongs to the failing drive. The two speed columns sample four steps
after intervention. prior_delta is the maximum absolute command difference
between modes before the trigger. Small differences (up to 0.0068) preclude
assuming bit-identical prefixes. All requests matched applied controls
within 1e-6. The brake changed the pedal to -1 in every case.

## Evidence

- 1100 had estimated overlap at 1.17 s versus 1.23 s for the nearest simulator
  centre. Speed fell to 1.69 versus 7.96 m/s and collision followed 18 steps
  after trigger. A plausible conflict can still lead to an adverse response.
- 1127 and 1158 projected overlap at 1.01 and 1.22 s versus 1.64 and 1.58 s.
  1155 projected lateral motion at 11.25 versus 8.31 m/s and predicted overlap
  where the centre model did not. Each crashed within 21 steps of triggering.
- 1134 also showed a surface-only warning, but crashed 125 steps later.
  The initial warning alone cannot explain this crash.
- On 1108, 1109, 1159, 1173 and 1197 the centre model also predicted
  overlap. Steering alone crashed 8–11 decisions after the first trigger.
  Conversely 1107, 1117, 1182 and 1185 recovered despite no predicted centre
  overlap at first trigger. On 1117 and 1182 even the lateral velocity signs
  disagree. A strict filter could discard useful interventions.
- No triggering cluster reused a previous midpoint shared by another current
  cluster at the first trigger. Four of five regressions had one cluster in
  each sampled frame. This weakens a many-to-one explanation. Equal cluster
  counts cannot exclude occlusion, changing visible surfaces or identity swaps.
  Simulator comparison uses the nearest centre to the triggering midpoint,
  not a known object match. Infinite TTC means no overlap within two seconds.
- Lane-relative heading errors at regression triggers were below 0.023 rad
  in magnitude and lateral offsets below 0.12 m. These do not measure yaw
  change on a bend. Absolute heading was absent from 008. Record it during
  matched reruns and isolate signed rotation from association. The speed drops
  support investigating response timing even if motion estimates improve.

## Pre-evaluation decisions

Keep 008 thresholds and hold time. Compare signed frame rotation alone and
unique nearest pairs gated at 2.5 m residual over 0.2 s alone. This gate
allows roughly 12.5 m/s of target motion. Test the combination only if both
isolated options improve clean arrivals or reduce crashes versus 008 without
increasing departures. Keep development targets fixed at >=85 clean, <=12
crashes, <=1 road departure, >=91% mean completion and <=2 regressions against
steering per 100. No historical or held-out driving.
