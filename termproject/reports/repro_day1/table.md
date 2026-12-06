# Day 1 Reproduction & Fault Harness Validation

- Start pose: `(0.303, 0.0, 0.05)` | Policy: `A_sym_v8`
- Occlusion params (`recommended`): `{'bias_start_m': 0.0339, 'loss_dist_m': 0.0216, 'bias_max_m': 0.0101, 'bias_dir': '+x (away from robot base / along arm approach axis)'}`

## V1 & V2 Verification
- **V1 (ideal 10 seeds)**: 10/10 success (pass criterion: >= 8/10, mean time 8.8 s)
- **V2 (obs & step_q parity)**: `max_obs_diff=0.00e+00`, `max_q_diff=0.00e+00`, `max_stepq_obs_diff=0.00e+00`, `max_stepq_joint_diff=0.00e+00`

## Preset Comparison (5 seeds each at start (0.303, 0, 0.05))

| Preset | Success | 1st Grasp | 1st Close (s) | Push (mm) | Stall (s) | Max Stall (s) | Retries | Visible | End Reasons |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| ideal | 5/5 (100%) | 5/5 | 2.3 | 9.18 | 0.00 | 0.00 | 0.00 | 100.0% | `{'success': 5}` |
| day1 | 0/5 (0%) | 0/5 | None | 0.00 | 27.49 | 11.14 | 0.00 | 34.8% | `{'grasp_fail': 5}` |
| day1_planA | 2/5 (40%) | 5/5 | 2.85 | 8.00 | 9.80 | 1.25 | 0.00 | 12.2% | `{'success': 2, 'timeout_carrying': 3}` |

## V3 Day 1 Reproduction Check
- Reproduced: **2/4**
- (a) Lost vision before close: `0/5` -> False
- (b) Empty close on 1st attempt: `0/5` -> False
- (c) Max stall >= 5.0 s: `5/5` -> True
- (d) Zero retries: `5/5` -> True

## Per-Seed Breakdown

| Preset | Seed | Success | End Reason | 1st Close (s) | Lost Vis @ Close | Empty Close | Push (mm) | Max Stall (s) | Retries | Vis % |
|---|---:|---|---|---:|---|---|---:|---:|---:|---:|
| ideal | 0 | True | success | 2.3 | False | False | 9.18 | 0.00 | 0 | 100.0% |
| ideal | 1 | True | success | 2.3 | False | False | 9.18 | 0.00 | 0 | 100.0% |
| ideal | 2 | True | success | 2.3 | False | False | 9.18 | 0.00 | 0 | 100.0% |
| ideal | 3 | True | success | 2.3 | False | False | 9.18 | 0.00 | 0 | 100.0% |
| ideal | 4 | True | success | 2.3 | False | False | 9.18 | 0.00 | 0 | 100.0% |
| day1 | 0 | False | grasp_fail | None | None | None | 0.00 | 8.90 | 0 | 34.8% |
| day1 | 1 | False | grasp_fail | None | None | None | 0.00 | 12.50 | 0 | 35.2% |
| day1 | 2 | False | grasp_fail | None | None | None | 0.00 | 13.15 | 0 | 34.2% |
| day1 | 3 | False | grasp_fail | None | None | None | 0.00 | 8.90 | 0 | 34.8% |
| day1 | 4 | False | grasp_fail | None | None | None | 0.00 | 12.25 | 0 | 35.2% |
| day1_planA | 0 | True | success | 2.85 | True | False | 8.82 | 1.15 | 0 | 23.5% |
| day1_planA | 1 | False | timeout_carrying | 2.85 | True | False | 6.74 | 1.35 | 0 | 4.2% |
| day1_planA | 2 | True | success | 2.85 | True | False | 8.16 | 1.40 | 0 | 22.0% |
| day1_planA | 3 | False | timeout_carrying | 2.85 | True | False | 8.13 | 1.50 | 0 | 6.3% |
| day1_planA | 4 | False | timeout_carrying | 2.85 | True | False | 8.13 | 0.85 | 0 | 5.2% |

## V3 Parameter Sweep (triggered because V3 < 4/4 on default day1)

| deadband_rad | close_time_s | bias_max_m | Reproduced | 1st Close (s) | Lost Vis | Empty Close | Max Stall (s) | Retries | Push (mm) | End Reason |
|---|---:|---:|---:|---:|---|---|---:|---:|---:|---|
| `0.015` | 1.20 | 0.010 | 3/4 | 2.45 | True | False | 7.35 | 0 | 13.96 | timeout_carrying |
| `0.015` | 1.20 | 0.018 | 3/4 | 2.65 | True | False | 10.05 | 0 | 17.33 | dropped |
| `0.015` | 1.20 | 0.025 | 3/4 | 2.8 | True | False | 10.75 | 0 | 23.86 | timeout_carrying |
| `0.015` | 1.50 | 0.010 | 3/4 | 2.45 | True | False | 16.05 | 0 | 14.05 | timeout_carrying |
| `0.015` | 1.50 | 0.018 | 3/4 | 2.65 | True | False | 19.25 | 0 | 17.34 | timeout_not_released |
| `0.015` | 1.50 | 0.025 | 3/4 | 2.8 | True | False | 21.05 | 0 | 23.88 | lift_fail |
| `0.020` | 1.20 | 0.010 | 3/4 | 2.8 | True | False | 24.40 | 0 | 16.85 | timeout_carrying |
| `0.020` | 1.20 | 0.018 | 2/4 | None | None | None | 11.40 | 0 | 2.80 | grasp_fail |
| `0.020` | 1.20 | 0.025 | 2/4 | 26.75 | False | True | 6.35 | 1 | 6.62 | grasp_fail |
| `0.020` | 1.50 | 0.010 | 3/4 | 2.8 | True | False | 22.00 | 0 | 16.85 | timeout_carrying |
| `0.020` | 1.50 | 0.018 | 2/4 | None | None | None | 11.40 | 0 | 2.80 | grasp_fail |
| `0.020` | 1.50 | 0.025 | 3/4 | 26.75 | False | True | 6.35 | 0 | 6.62 | grasp_fail |
| `0.040` | 1.20 | 0.010 | 2/4 | None | None | None | 18.10 | 0 | 0.00 | grasp_fail |
| `0.040` | 1.20 | 0.018 | 2/4 | None | None | None | 14.85 | 0 | 1.52 | grasp_fail |
| `0.040` | 1.20 | 0.025 | 2/4 | None | None | None | 17.60 | 0 | 0.94 | grasp_fail |
| `0.040` | 1.50 | 0.010 | 2/4 | None | None | None | 18.10 | 0 | 0.00 | grasp_fail |
| `0.040` | 1.50 | 0.018 | 2/4 | None | None | None | 14.85 | 0 | 1.52 | grasp_fail |
| `0.040` | 1.50 | 0.025 | 2/4 | None | None | None | 17.60 | 0 | 0.94 | grasp_fail |
| `joint[0.005,0.005,0.04,0.015,0.04,0.005]` | 1.20 | 0.010 | 3/4 | 2.35 | True | False | 15.80 | 0 | 14.28 | dropped |
| `joint[0.005,0.005,0.04,0.015,0.04,0.005]` | 1.20 | 0.018 | 3/4 | 2.45 | True | False | 13.55 | 0 | 17.02 | timeout_carrying |
| `joint[0.005,0.005,0.04,0.015,0.04,0.005]` | 1.20 | 0.025 | 3/4 | 2.65 | True | False | 26.85 | 0 | 22.02 | lift_fail |
| `joint[0.005,0.005,0.04,0.015,0.04,0.005]` | 1.50 | 0.010 | 3/4 | 2.35 | True | False | 22.55 | 0 | 14.28 | timeout_carrying |
| `joint[0.005,0.005,0.04,0.015,0.04,0.005]` | 1.50 | 0.018 | 3/4 | 2.45 | True | False | 21.75 | 0 | 19.43 | timeout_carrying |
| `joint[0.005,0.005,0.04,0.015,0.04,0.005]` | 1.50 | 0.025 | 3/4 | 2.65 | True | False | 26.80 | 0 | 22.02 | lift_fail |
