# Post-Fix Fault Matrix Verification (I9)

- Total episodes: `3483` | Quick: `False` | Elapsed: `0.1 s`
- Grid: x=[0.27, 0.3, 0.33], y=[-0.06, 0.0, 0.06], yaw_deg=[0, 30, 45], seeds=[0, 1, 2]
- Configs: `off` (Plan A/Recovery OFF), `planA_fixed` (P0-fixed `RealRunnerAdapter` + `real.yaml`, Recovery OFF), `planA_fixed_recovery` (+ `RecoveryWrapper` ON)
- Before baseline source: `reports/fault_matrix/results.jsonl` (A8, `A_sym_v8`, N=81/cell)

## 1. A_sym_v8 Before (A8) vs After (Post-Fix) Comparison

| Fault | A8 off | A8 on | Post off | Post planA_fixed | Post planA_fixed_recovery | Δ fixed vs A8 on (%p) | Δ rec vs A8 on (%p) | A8 on Drop | Post fixed Drop | Post rec Drop | Post rec Triggers |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| ideal | 92.6% (75/81) | 88.9% (72/81) | 92.6% (75/81) | 88.9% (72/81) | 88.9% (72/81) | +0.0 | +0.0 | 3.7% | 3.7% | 3.7% | `{}` |
| occ_real | 40.7% (33/81) | 70.4% (57/81) | 40.7% (33/81) | 63.0% (51/81) | 70.4% (57/81) | -7.4 | +0.0 | 7.4% | 14.8% | 11.1% | `{'arm_stall': 15, 'empty_close': 9}` |
| bias_10mm | 25.9% (21/81) | 44.4% (36/81) | 25.9% (21/81) | 59.3% (48/81) | 59.3% (48/81) | +14.8 | +14.8 | 29.6% | 11.1% | 11.1% | `{'empty_close': 6}` |
| deadband_0.02 | 0.0% (0/81) | 55.6% (45/81) | 0.0% (0/81) | 70.4% (57/81) | 63.0% (51/81) | +14.8 | +7.4 | 25.9% | 11.1% | 14.8% | `{'empty_close': 18}` |
| deadband_0.04 | 0.0% (0/81) | 37.0% (30/81) | 0.0% (0/81) | 14.8% (12/81) | 14.8% (12/81) | -22.2 | -22.2 | 22.2% | 44.4% | 44.4% | `{'empty_close': 18, 'arm_stall': 3}` |
| day1 | 0.0% (0/81) | 30.9% (25/81) | 0.0% (0/81) | 14.8% (12/81) | 14.8% (12/81) | -16.0 | -16.0 | 39.5% | 29.6% | 32.1% | `{'arm_stall': 6, 'empty_close': 29}` |
| day1_no_occ | 0.0% (0/81) | 29.6% (24/81) | 0.0% (0/81) | 16.0% (13/81) | 16.0% (13/81) | -13.6 | -13.6 | 25.9% | 42.0% | 44.4% | `{'empty_close': 17, 'arm_stall': 7}` |
| day1_no_servo | 45.7% (37/81) | 64.2% (52/81) | 45.7% (37/81) | 63.0% (51/81) | 87.7% (71/81) | -1.2 | +23.5 | 3.7% | 4.9% | 4.9% | `{'arm_stall': 23, 'empty_close': 2}` |

## 2. A_sym_v8 Full Cell Metrics

| Fault | Config | N | Success | 1st Grasp | Drop (end) | Drop (any) | Retry | Rec Count | Max Stall (s) | Push (mm) | Visible | Time-to-Succ (s) | End Reasons |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| ideal | off | 81 | 92.6% (75/81) | 100.0% | 0.0% | 22.2% | 0.00 | 0.00 | 0.30 | 10.72 | 100.0% | 10.96 | `{'success': 75, 'out_of_area': 3, 'timeout_carrying': 3}` |
| ideal | planA_fixed | 81 | 88.9% (72/81) | 100.0% | 3.7% | 14.8% | 0.00 | 0.00 | 0.13 | 1.79 | 100.0% | 9.73 | `{'success': 72, 'dropped': 3, 'outside_goal': 3, 'timeout_carrying': 3}` |
| ideal | planA_fixed_recovery | 81 | 88.9% (72/81) | 100.0% | 3.7% | 14.8% | 0.00 | 0.00 | 0.13 | 1.79 | 100.0% | 9.73 | `{'success': 72, 'dropped': 3, 'outside_goal': 3, 'timeout_carrying': 3}` |
| occ_real | off | 81 | 40.7% (33/81) | 100.0% | 14.8% | 25.9% | 0.15 | 0.00 | 1.99 | 13.65 | 14.9% | 10.76 | `{'success': 33, 'outside_goal': 21, 'dropped': 12, 'timeout_carrying': 3, 'lift_fail': 3, 'out_of_area': 3, 'grasp_fail': 3, 'timeout_not_released': 3}` |
| occ_real | planA_fixed | 81 | 63.0% (51/81) | 100.0% | 14.8% | 29.6% | 0.19 | 0.00 | 1.54 | 7.62 | 16.7% | 10.28 | `{'outside_goal': 15, 'success': 51, 'dropped': 12, 'lift_fail': 3}` |
| occ_real | planA_fixed_recovery | 81 | 70.4% (57/81) | 100.0% | 11.1% | 29.6% | 0.19 | 0.30 | 0.76 | 7.62 | 20.6% | 10.99 | `{'outside_goal': 12, 'success': 57, 'dropped': 9, 'timeout_not_released': 3}` |
| bias_10mm | off | 81 | 25.9% (21/81) | 81.5% | 29.6% | 33.3% | 0.41 | 0.00 | 0.86 | 54.45 | 100.0% | 9.01 | `{'grasp_fail': 21, 'success': 21, 'timeout_carrying': 6, 'dropped': 24, 'timeout_not_released': 3, 'outside_goal': 6}` |
| bias_10mm | planA_fixed | 81 | 59.3% (48/81) | 92.6% | 11.1% | 44.4% | 0.00 | 0.00 | 0.08 | 6.17 | 100.0% | 9.93 | `{'timeout_carrying': 12, 'outside_goal': 6, 'success': 48, 'timeout_not_released': 3, 'dropped': 9, 'out_of_area': 3}` |
| bias_10mm | planA_fixed_recovery | 81 | 59.3% (48/81) | 92.6% | 11.1% | 44.4% | 0.00 | 0.07 | 0.08 | 6.17 | 100.0% | 9.93 | `{'timeout_carrying': 12, 'outside_goal': 9, 'success': 48, 'dropped': 9, 'out_of_area': 3}` |
| deadband_0.02 | off | 81 | 0.0% (0/81) | 96.3% | 3.7% | 11.1% | 0.44 | 0.00 | 16.37 | 7.47 | 100.0% | - | `{'timeout_carrying': 54, 'grasp_fail': 6, 'lift_fail': 12, 'out_of_area': 3, 'timeout_not_released': 3, 'dropped': 3}` |
| deadband_0.02 | planA_fixed | 81 | 70.4% (57/81) | 100.0% | 11.1% | 33.3% | 0.04 | 0.00 | 1.01 | 2.07 | 100.0% | 13.19 | `{'success': 57, 'timeout_carrying': 12, 'dropped': 9, 'timeout_not_released': 3}` |
| deadband_0.02 | planA_fixed_recovery | 81 | 63.0% (51/81) | 100.0% | 14.8% | 33.3% | 0.15 | 0.22 | 1.04 | 2.07 | 100.0% | 12.44 | `{'success': 51, 'dropped': 12, 'timeout_carrying': 12, 'outside_goal': 3, 'timeout_not_released': 3}` |
| deadband_0.04 | off | 81 | 0.0% (0/81) | 11.1% | 0.0% | 0.0% | 0.07 | 0.00 | 21.38 | 0.60 | 100.0% | - | `{'grasp_fail': 72, 'lift_fail': 9}` |
| deadband_0.04 | planA_fixed | 81 | 14.8% (12/81) | 100.0% | 44.4% | 74.1% | 0.07 | 0.00 | 1.95 | 3.01 | 100.0% | 17.19 | `{'dropped': 36, 'timeout_carrying': 18, 'lift_fail': 9, 'outside_goal': 3, 'timeout_not_released': 3, 'success': 12}` |
| deadband_0.04 | planA_fixed_recovery | 81 | 14.8% (12/81) | 100.0% | 44.4% | 74.1% | 0.15 | 0.26 | 1.92 | 3.01 | 100.0% | 17.19 | `{'dropped': 36, 'timeout_carrying': 18, 'lift_fail': 9, 'outside_goal': 3, 'timeout_not_released': 3, 'success': 12}` |
| day1 | off | 81 | 0.0% (0/81) | 11.1% | 0.0% | 0.0% | 0.00 | 0.00 | 19.92 | 1.39 | 70.4% | - | `{'grasp_fail': 73, 'lift_fail': 8}` |
| day1 | planA_fixed | 81 | 14.8% (12/81) | 98.8% | 29.6% | 39.5% | 0.58 | 0.00 | 2.88 | 7.45 | 13.9% | 16.63 | `{'dropped': 24, 'success': 12, 'timeout_carrying': 29, 'timeout_not_released': 2, 'outside_goal': 7, 'out_of_area': 2, 'lift_fail': 3, 'grasp_fail': 2}` |
| day1 | planA_fixed_recovery | 81 | 14.8% (12/81) | 98.8% | 32.1% | 39.5% | 0.21 | 0.43 | 2.70 | 7.48 | 17.2% | 16.88 | `{'dropped': 26, 'success': 12, 'timeout_carrying': 29, 'grasp_fail': 2, 'timeout_not_released': 2, 'outside_goal': 9, 'lift_fail': 1}` |
| day1 | planA_fixed_no_trim | 81 | 0.0% (0/81) | 11.1% | 0.0% | 0.0% | 0.42 | 0.00 | 19.79 | 0.24 | 69.1% | - | `{'grasp_fail': 72, 'timeout_carrying': 7, 'timeout_not_released': 1, 'outside_goal': 1}` |
| day1 | planA_fixed_no_freeze | 81 | 12.3% (10/81) | 98.8% | 30.9% | 46.9% | 0.58 | 0.00 | 2.96 | 7.47 | 12.4% | 17.30 | `{'dropped': 25, 'timeout_carrying': 26, 'outside_goal': 11, 'out_of_area': 2, 'timeout_not_released': 4, 'success': 10, 'lift_fail': 2, 'grasp_fail': 1}` |
| day1 | planA_fixed_no_hold | 81 | 27.2% (22/81) | 98.8% | 30.9% | 44.4% | 0.27 | 0.00 | 3.31 | 8.99 | 13.3% | 17.31 | `{'dropped': 25, 'success': 22, 'timeout_carrying': 19, 'lift_fail': 2, 'timeout_not_released': 8, 'outside_goal': 3, 'grasp_fail': 1, 'out_of_area': 1}` |
| day1_no_occ | off | 81 | 0.0% (0/81) | 12.3% | 0.0% | 0.0% | 0.00 | 0.00 | 19.84 | 0.74 | 100.0% | - | `{'grasp_fail': 71, 'lift_fail': 7, 'timeout_not_released': 2, 'timeout_carrying': 1}` |
| day1_no_occ | planA_fixed | 81 | 16.0% (13/81) | 100.0% | 42.0% | 70.4% | 0.06 | 0.00 | 2.30 | 3.28 | 98.7% | 18.64 | `{'dropped': 34, 'timeout_not_released': 3, 'out_of_area': 2, 'timeout_carrying': 19, 'lift_fail': 5, 'success': 13, 'outside_goal': 5}` |
| day1_no_occ | planA_fixed_recovery | 81 | 16.0% (13/81) | 100.0% | 44.4% | 69.1% | 0.02 | 0.30 | 2.18 | 3.28 | 98.6% | 18.64 | `{'dropped': 36, 'timeout_carrying': 18, 'out_of_area': 2, 'lift_fail': 2, 'success': 13, 'timeout_not_released': 2, 'outside_goal': 8}` |
| day1_no_occ | planA_fixed_no_freeze | 81 | 7.4% (6/81) | 100.0% | 54.3% | 84.0% | 0.04 | 0.00 | 2.90 | 3.40 | 99.3% | 16.60 | `{'timeout_carrying': 20, 'dropped': 44, 'lift_fail': 2, 'timeout_not_released': 5, 'outside_goal': 2, 'out_of_area': 2, 'success': 6}` |
| day1_no_occ | planA_fixed_no_hold | 81 | 12.3% (10/81) | 100.0% | 30.9% | 49.4% | 0.12 | 0.00 | 5.18 | 4.39 | 99.5% | 18.63 | `{'lift_fail': 7, 'timeout_carrying': 32, 'dropped': 25, 'timeout_not_released': 3, 'success': 10, 'outside_goal': 1, 'grasp_fail': 1, 'out_of_area': 2}` |
| day1_no_servo | off | 81 | 45.7% (37/81) | 100.0% | 9.9% | 21.0% | 0.33 | 0.00 | 2.33 | 13.20 | 11.7% | 10.65 | `{'outside_goal': 30, 'success': 37, 'dropped': 8, 'timeout_not_released': 2, 'timeout_carrying': 1, 'lift_fail': 2, 'grasp_fail': 1}` |
| day1_no_servo | planA_fixed | 81 | 63.0% (51/81) | 100.0% | 4.9% | 17.3% | 0.12 | 0.00 | 1.83 | 6.56 | 15.8% | 10.27 | `{'outside_goal': 20, 'success': 51, 'timeout_carrying': 2, 'lift_fail': 1, 'dropped': 4, 'out_of_area': 2, 'timeout_not_released': 1}` |
| day1_no_servo | planA_fixed_recovery | 81 | 87.7% (71/81) | 100.0% | 4.9% | 16.0% | 0.12 | 0.31 | 0.79 | 6.56 | 19.1% | 12.46 | `{'success': 71, 'timeout_carrying': 3, 'dropped': 4, 'out_of_area': 2, 'outside_goal': 1}` |
| day1_no_servo | planA_fixed_no_freeze | 81 | 63.0% (51/81) | 100.0% | 3.7% | 13.6% | 0.00 | 0.00 | 1.79 | 8.48 | 16.2% | 10.12 | `{'outside_goal': 24, 'success': 51, 'timeout_carrying': 1, 'dropped': 3, 'timeout_not_released': 1, 'out_of_area': 1}` |
| day1_no_servo | planA_fixed_no_hold | 81 | 60.5% (49/81) | 100.0% | 12.3% | 19.8% | 0.01 | 0.00 | 1.35 | 11.06 | 18.2% | 10.84 | `{'success': 49, 'outside_goal': 19, 'dropped': 10, 'timeout_carrying': 1, 'out_of_area': 2}` |

## 3. Plan A Feature Contribution (planA_fixed - planA_fixed_no_X, %p) & `ideal` Side-Effect Check

- `ideal` A_sym_v8: A8 `off` **92.6%** | A8 `on` **88.9%** | Post `off` **92.6%** | Post `planA_fixed` **88.9%** | Post `planA_fixed_recovery` **88.9%**

| Combo Fault | A8 on | Post planA_fixed | A8 freeze (%p) | Post freeze (%p) | A8 hold (%p) | Post hold (%p) | A8 trim (%p) | Post trim (%p) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| day1 | 30.9% | 14.8% | +0.0 | +2.5 | -4.9 | -12.3 | +30.9 | +14.8 |
| day1_no_occ | 29.6% | 16.0% | -4.9 | +8.6 | +11.1 | +3.7 | +29.6 | - |
| day1_no_servo | 64.2% | 63.0% | +8.6 | +0.0 | +11.1 | +2.5 | +1.2 | - |

## 4. Start Boundary Vulnerability Recovery (`day1` marginal success by x, y, yaw_deg)

| Axis | Value | A8 A_sym_v8 on | Post A_sym_v8 fixed | Post A_sym_v8 fixed+rec | Post B_dr_v8 fixed | Post B_dr_v8 fixed+rec |
|---|---:|---:|---:|---:|---:|---:|
| x | 0.27 | 48.1% (13/27) | 14.8% (4/27) | 11.1% (3/27) | 33.3% (9/27) | 29.6% (8/27) |
| x | 0.3 | 33.3% (9/27) | 29.6% (8/27) | 29.6% (8/27) | 51.9% (14/27) | 51.9% (14/27) |
| x | 0.33 | 11.1% (3/27) | 0.0% (0/27) | 3.7% (1/27) | 40.7% (11/27) | 37.0% (10/27) |
| y | -0.06 | 48.1% (13/27) | 22.2% (6/27) | 22.2% (6/27) | 51.9% (14/27) | 44.4% (12/27) |
| y | 0.0 | 25.9% (7/27) | 7.4% (2/27) | 7.4% (2/27) | 33.3% (9/27) | 33.3% (9/27) |
| y | 0.06 | 18.5% (5/27) | 14.8% (4/27) | 14.8% (4/27) | 40.7% (11/27) | 40.7% (11/27) |
| yaw_deg | 0 | 7.4% (2/27) | 7.4% (2/27) | 7.4% (2/27) | 48.1% (13/27) | 44.4% (12/27) |
| yaw_deg | 30 | 48.1% (13/27) | 18.5% (5/27) | 18.5% (5/27) | 37.0% (10/27) | 33.3% (9/27) |
| yaw_deg | 45 | 37.0% (10/27) | 18.5% (5/27) | 18.5% (5/27) | 40.7% (11/27) | 40.7% (11/27) |

## 5. Policy Comparison: A_sym_v8 vs B_dr_v8 (Post-Fix)

| Fault | Config | N | A_sym_v8 Success | B_dr_v8 Success | Δ (B-A, %p) | A Drop | B Drop | A Push (mm) | B Push (mm) | A Max Stall (s) | B Max Stall (s) | A Rec/ep | B Rec/ep |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ideal | off | 81 | 92.6% (75/81) | 72.8% (59/81) | -19.8 | 0.0% | 9.9% | 10.72 | 10.95 | 0.30 | 0.32 | 0.00 | 0.00 |
| ideal | planA_fixed | 81 | 88.9% (72/81) | 66.7% (54/81) | -22.2 | 3.7% | 14.8% | 1.79 | 2.55 | 0.13 | 0.90 | 0.00 | 0.00 |
| ideal | planA_fixed_recovery | 81 | 88.9% (72/81) | 69.1% (56/81) | -19.8 | 3.7% | 16.0% | 1.79 | 2.55 | 0.13 | 0.38 | 0.00 | 0.60 |
| occ_real | off | 81 | 40.7% (33/81) | 42.0% (34/81) | +1.2 | 14.8% | 11.1% | 13.65 | 16.68 | 1.99 | 1.79 | 0.00 | 0.00 |
| occ_real | planA_fixed | 81 | 63.0% (51/81) | 45.7% (37/81) | -17.3 | 14.8% | 12.3% | 7.62 | 8.10 | 1.54 | 2.05 | 0.00 | 0.00 |
| occ_real | planA_fixed_recovery | 81 | 70.4% (57/81) | 61.7% (50/81) | -8.6 | 11.1% | 8.6% | 7.62 | 8.10 | 0.76 | 0.64 | 0.30 | 0.63 |
| bias_10mm | off | 81 | 25.9% (21/81) | 28.4% (23/81) | +2.5 | 29.6% | 19.8% | 54.45 | 63.91 | 0.86 | 0.33 | 0.00 | 0.00 |
| bias_10mm | planA_fixed | 81 | 59.3% (48/81) | 53.1% (43/81) | -6.2 | 11.1% | 25.9% | 6.17 | 6.89 | 0.08 | 0.97 | 0.00 | 0.00 |
| bias_10mm | planA_fixed_recovery | 81 | 59.3% (48/81) | 56.8% (46/81) | -2.5 | 11.1% | 24.7% | 6.17 | 6.89 | 0.08 | 0.29 | 0.07 | 0.44 |
| day1 | off | 81 | 0.0% (0/81) | 0.0% (0/81) | +0.0 | 0.0% | 0.0% | 1.39 | 0.35 | 19.92 | 22.56 | 0.00 | 0.00 |
| day1 | planA_fixed | 81 | 14.8% (12/81) | 42.0% (34/81) | +27.2 | 29.6% | 24.7% | 7.45 | 7.40 | 2.88 | 2.64 | 0.00 | 0.00 |
| day1 | planA_fixed_recovery | 81 | 14.8% (12/81) | 39.5% (32/81) | +24.7 | 32.1% | 22.2% | 7.48 | 7.24 | 2.70 | 2.21 | 0.43 | 0.57 |

## 6. Failure Reason Distribution (Post-Fix All Cells)

| Policy | Fault | Config | N | Success | Stall/Timeout | Push/Outside | Dropped | Raw End Reasons |
|---|---|---|---:|---:|---:|---:|---:|---|
| A_sym_v8 | ideal | off | 81 | 75 (92.6%) | 3 (3.7%) | 3 (3.7%) | 0 (0.0%) | `{'success': 75, 'out_of_area': 3, 'timeout_carrying': 3}` |
| A_sym_v8 | ideal | planA_fixed | 81 | 72 (88.9%) | 3 (3.7%) | 3 (3.7%) | 3 (3.7%) | `{'success': 72, 'dropped': 3, 'outside_goal': 3, 'timeout_carrying': 3}` |
| A_sym_v8 | ideal | planA_fixed_recovery | 81 | 72 (88.9%) | 3 (3.7%) | 3 (3.7%) | 3 (3.7%) | `{'success': 72, 'dropped': 3, 'outside_goal': 3, 'timeout_carrying': 3}` |
| A_sym_v8 | occ_real | off | 81 | 33 (40.7%) | 12 (14.8%) | 24 (29.6%) | 12 (14.8%) | `{'success': 33, 'outside_goal': 21, 'dropped': 12, 'timeout_carrying': 3, 'lift_fail': 3, 'out_of_area': 3, 'grasp_fail': 3, 'timeout_not_released': 3}` |
| A_sym_v8 | occ_real | planA_fixed | 81 | 51 (63.0%) | 3 (3.7%) | 15 (18.5%) | 12 (14.8%) | `{'outside_goal': 15, 'success': 51, 'dropped': 12, 'lift_fail': 3}` |
| A_sym_v8 | occ_real | planA_fixed_recovery | 81 | 57 (70.4%) | 3 (3.7%) | 12 (14.8%) | 9 (11.1%) | `{'outside_goal': 12, 'success': 57, 'dropped': 9, 'timeout_not_released': 3}` |
| A_sym_v8 | bias_10mm | off | 81 | 21 (25.9%) | 30 (37.0%) | 6 (7.4%) | 24 (29.6%) | `{'grasp_fail': 21, 'success': 21, 'timeout_carrying': 6, 'dropped': 24, 'timeout_not_released': 3, 'outside_goal': 6}` |
| A_sym_v8 | bias_10mm | planA_fixed | 81 | 48 (59.3%) | 15 (18.5%) | 9 (11.1%) | 9 (11.1%) | `{'timeout_carrying': 12, 'outside_goal': 6, 'success': 48, 'timeout_not_released': 3, 'dropped': 9, 'out_of_area': 3}` |
| A_sym_v8 | bias_10mm | planA_fixed_recovery | 81 | 48 (59.3%) | 12 (14.8%) | 12 (14.8%) | 9 (11.1%) | `{'timeout_carrying': 12, 'outside_goal': 9, 'success': 48, 'dropped': 9, 'out_of_area': 3}` |
| A_sym_v8 | deadband_0.02 | off | 81 | 0 (0.0%) | 75 (92.6%) | 3 (3.7%) | 3 (3.7%) | `{'timeout_carrying': 54, 'grasp_fail': 6, 'lift_fail': 12, 'out_of_area': 3, 'timeout_not_released': 3, 'dropped': 3}` |
| A_sym_v8 | deadband_0.02 | planA_fixed | 81 | 57 (70.4%) | 15 (18.5%) | 0 (0.0%) | 9 (11.1%) | `{'success': 57, 'timeout_carrying': 12, 'dropped': 9, 'timeout_not_released': 3}` |
| A_sym_v8 | deadband_0.02 | planA_fixed_recovery | 81 | 51 (63.0%) | 15 (18.5%) | 3 (3.7%) | 12 (14.8%) | `{'success': 51, 'dropped': 12, 'timeout_carrying': 12, 'outside_goal': 3, 'timeout_not_released': 3}` |
| A_sym_v8 | deadband_0.04 | off | 81 | 0 (0.0%) | 81 (100.0%) | 0 (0.0%) | 0 (0.0%) | `{'grasp_fail': 72, 'lift_fail': 9}` |
| A_sym_v8 | deadband_0.04 | planA_fixed | 81 | 12 (14.8%) | 30 (37.0%) | 3 (3.7%) | 36 (44.4%) | `{'dropped': 36, 'timeout_carrying': 18, 'lift_fail': 9, 'outside_goal': 3, 'timeout_not_released': 3, 'success': 12}` |
| A_sym_v8 | deadband_0.04 | planA_fixed_recovery | 81 | 12 (14.8%) | 30 (37.0%) | 3 (3.7%) | 36 (44.4%) | `{'dropped': 36, 'timeout_carrying': 18, 'lift_fail': 9, 'outside_goal': 3, 'timeout_not_released': 3, 'success': 12}` |
| A_sym_v8 | day1 | off | 81 | 0 (0.0%) | 81 (100.0%) | 0 (0.0%) | 0 (0.0%) | `{'grasp_fail': 73, 'lift_fail': 8}` |
| A_sym_v8 | day1 | planA_fixed | 81 | 12 (14.8%) | 36 (44.4%) | 9 (11.1%) | 24 (29.6%) | `{'dropped': 24, 'success': 12, 'timeout_carrying': 29, 'timeout_not_released': 2, 'outside_goal': 7, 'out_of_area': 2, 'lift_fail': 3, 'grasp_fail': 2}` |
| A_sym_v8 | day1 | planA_fixed_recovery | 81 | 12 (14.8%) | 34 (42.0%) | 9 (11.1%) | 26 (32.1%) | `{'dropped': 26, 'success': 12, 'timeout_carrying': 29, 'grasp_fail': 2, 'timeout_not_released': 2, 'outside_goal': 9, 'lift_fail': 1}` |
| A_sym_v8 | day1_no_occ | off | 81 | 0 (0.0%) | 81 (100.0%) | 0 (0.0%) | 0 (0.0%) | `{'grasp_fail': 71, 'lift_fail': 7, 'timeout_not_released': 2, 'timeout_carrying': 1}` |
| A_sym_v8 | day1_no_occ | planA_fixed | 81 | 13 (16.0%) | 27 (33.3%) | 7 (8.6%) | 34 (42.0%) | `{'dropped': 34, 'timeout_not_released': 3, 'out_of_area': 2, 'timeout_carrying': 19, 'lift_fail': 5, 'success': 13, 'outside_goal': 5}` |
| A_sym_v8 | day1_no_occ | planA_fixed_recovery | 81 | 13 (16.0%) | 22 (27.2%) | 10 (12.3%) | 36 (44.4%) | `{'dropped': 36, 'timeout_carrying': 18, 'out_of_area': 2, 'lift_fail': 2, 'success': 13, 'timeout_not_released': 2, 'outside_goal': 8}` |
| A_sym_v8 | day1_no_servo | off | 81 | 37 (45.7%) | 6 (7.4%) | 30 (37.0%) | 8 (9.9%) | `{'outside_goal': 30, 'success': 37, 'dropped': 8, 'timeout_not_released': 2, 'timeout_carrying': 1, 'lift_fail': 2, 'grasp_fail': 1}` |
| A_sym_v8 | day1_no_servo | planA_fixed | 81 | 51 (63.0%) | 4 (4.9%) | 22 (27.2%) | 4 (4.9%) | `{'outside_goal': 20, 'success': 51, 'timeout_carrying': 2, 'lift_fail': 1, 'dropped': 4, 'out_of_area': 2, 'timeout_not_released': 1}` |
| A_sym_v8 | day1_no_servo | planA_fixed_recovery | 81 | 71 (87.7%) | 3 (3.7%) | 3 (3.7%) | 4 (4.9%) | `{'success': 71, 'timeout_carrying': 3, 'dropped': 4, 'out_of_area': 2, 'outside_goal': 1}` |
| A_sym_v8 | day1 | planA_fixed_no_trim | 81 | 0 (0.0%) | 80 (98.8%) | 1 (1.2%) | 0 (0.0%) | `{'grasp_fail': 72, 'timeout_carrying': 7, 'timeout_not_released': 1, 'outside_goal': 1}` |
| A_sym_v8 | day1 | planA_fixed_no_freeze | 81 | 10 (12.3%) | 33 (40.7%) | 13 (16.0%) | 25 (30.9%) | `{'dropped': 25, 'timeout_carrying': 26, 'outside_goal': 11, 'out_of_area': 2, 'timeout_not_released': 4, 'success': 10, 'lift_fail': 2, 'grasp_fail': 1}` |
| A_sym_v8 | day1 | planA_fixed_no_hold | 81 | 22 (27.2%) | 30 (37.0%) | 4 (4.9%) | 25 (30.9%) | `{'dropped': 25, 'success': 22, 'timeout_carrying': 19, 'lift_fail': 2, 'timeout_not_released': 8, 'outside_goal': 3, 'grasp_fail': 1, 'out_of_area': 1}` |
| A_sym_v8 | day1_no_occ | planA_fixed_no_freeze | 81 | 6 (7.4%) | 27 (33.3%) | 4 (4.9%) | 44 (54.3%) | `{'timeout_carrying': 20, 'dropped': 44, 'lift_fail': 2, 'timeout_not_released': 5, 'outside_goal': 2, 'out_of_area': 2, 'success': 6}` |
| A_sym_v8 | day1_no_occ | planA_fixed_no_hold | 81 | 10 (12.3%) | 43 (53.1%) | 3 (3.7%) | 25 (30.9%) | `{'lift_fail': 7, 'timeout_carrying': 32, 'dropped': 25, 'timeout_not_released': 3, 'success': 10, 'outside_goal': 1, 'grasp_fail': 1, 'out_of_area': 2}` |
| A_sym_v8 | day1_no_servo | planA_fixed_no_freeze | 81 | 51 (63.0%) | 2 (2.5%) | 25 (30.9%) | 3 (3.7%) | `{'outside_goal': 24, 'success': 51, 'timeout_carrying': 1, 'dropped': 3, 'timeout_not_released': 1, 'out_of_area': 1}` |
| A_sym_v8 | day1_no_servo | planA_fixed_no_hold | 81 | 49 (60.5%) | 1 (1.2%) | 21 (25.9%) | 10 (12.3%) | `{'success': 49, 'outside_goal': 19, 'dropped': 10, 'timeout_carrying': 1, 'out_of_area': 2}` |
| B_dr_v8 | ideal | off | 81 | 59 (72.8%) | 7 (8.6%) | 7 (8.6%) | 8 (9.9%) | `{'success': 59, 'out_of_area': 4, 'dropped': 8, 'timeout_carrying': 4, 'outside_goal': 3, 'timeout_not_released': 1, 'lift_fail': 1, 'grasp_fail': 1}` |
| B_dr_v8 | ideal | planA_fixed | 81 | 54 (66.7%) | 8 (9.9%) | 7 (8.6%) | 12 (14.8%) | `{'success': 54, 'dropped': 12, 'timeout_carrying': 5, 'out_of_area': 4, 'outside_goal': 3, 'timeout_not_released': 2, 'lift_fail': 1}` |
| B_dr_v8 | ideal | planA_fixed_recovery | 81 | 56 (69.1%) | 12 (14.8%) | 0 (0.0%) | 13 (16.0%) | `{'success': 56, 'timeout_carrying': 6, 'dropped': 13, 'timeout_not_released': 4, 'lift_fail': 2}` |
| B_dr_v8 | occ_real | off | 81 | 34 (42.0%) | 20 (24.7%) | 18 (22.2%) | 9 (11.1%) | `{'timeout_not_released': 6, 'outside_goal': 13, 'out_of_area': 5, 'success': 34, 'timeout_carrying': 9, 'dropped': 9, 'grasp_fail': 3, 'lift_fail': 2}` |
| B_dr_v8 | occ_real | planA_fixed | 81 | 37 (45.7%) | 11 (13.6%) | 23 (28.4%) | 10 (12.3%) | `{'timeout_not_released': 4, 'outside_goal': 16, 'success': 37, 'dropped': 10, 'timeout_carrying': 7, 'out_of_area': 7}` |
| B_dr_v8 | occ_real | planA_fixed_recovery | 81 | 50 (61.7%) | 11 (13.6%) | 13 (16.0%) | 7 (8.6%) | `{'success': 50, 'dropped': 7, 'timeout_carrying': 8, 'timeout_not_released': 2, 'outside_goal': 10, 'out_of_area': 3, 'lift_fail': 1}` |
| B_dr_v8 | bias_10mm | off | 81 | 23 (28.4%) | 23 (28.4%) | 19 (23.5%) | 16 (19.8%) | `{'success': 23, 'dropped': 16, 'outside_goal': 15, 'grasp_fail': 19, 'out_of_area': 4, 'timeout_carrying': 3, 'lift_fail': 1}` |
| B_dr_v8 | bias_10mm | planA_fixed | 81 | 43 (53.1%) | 5 (6.2%) | 12 (14.8%) | 21 (25.9%) | `{'success': 43, 'dropped': 21, 'outside_goal': 9, 'timeout_carrying': 2, 'lift_fail': 1, 'out_of_area': 3, 'timeout_not_released': 1, 'grasp_fail': 1}` |
| B_dr_v8 | bias_10mm | planA_fixed_recovery | 81 | 46 (56.8%) | 6 (7.4%) | 9 (11.1%) | 20 (24.7%) | `{'success': 46, 'dropped': 20, 'outside_goal': 8, 'timeout_not_released': 1, 'lift_fail': 3, 'timeout_carrying': 1, 'out_of_area': 1, 'grasp_fail': 1}` |
| B_dr_v8 | day1 | off | 81 | 0 (0.0%) | 81 (100.0%) | 0 (0.0%) | 0 (0.0%) | `{'grasp_fail': 80, 'lift_fail': 1}` |
| B_dr_v8 | day1 | planA_fixed | 81 | 34 (42.0%) | 15 (18.5%) | 12 (14.8%) | 20 (24.7%) | `{'success': 34, 'outside_goal': 10, 'timeout_carrying': 8, 'dropped': 20, 'lift_fail': 4, 'grasp_fail': 3, 'out_of_area': 2}` |
| B_dr_v8 | day1 | planA_fixed_recovery | 81 | 32 (39.5%) | 17 (21.0%) | 14 (17.3%) | 18 (22.2%) | `{'outside_goal': 13, 'success': 32, 'timeout_carrying': 11, 'dropped': 18, 'lift_fail': 4, 'grasp_fail': 2, 'out_of_area': 1}` |
