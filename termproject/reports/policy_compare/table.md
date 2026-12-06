# Policy Comparison: A_sym_v8 vs B_dr_v8

- Total episodes: `864` | Quick: `False` | Elapsed: `542.3 s`
- Starts: x=[0.27, 0.3, 0.33], y=[-0.06, 0.0, 0.06], yaw_deg=[0, 45]
- Fixed Config `off`: `trim_ki=0.0, freeze_vision_dist_m=0.0, close_hold_q_rad=None`
- Fixed Config `on` (Plan A baseline): `trim_ki=4.5, trim_max_rad=0.14, trim_deadzone_rad=0.002, freeze_vision_dist_m=0.06, freeze_vision_max_z_m=0.065, close_hold_q_rad=0.2`
- Fixed Occlusion (`occ_real`, `day1_no_servo`, `day1`): `bias_start_m=0.0339, loss_dist_m=0.0216, bias_max_m=0.0101, bias_dir=+x`

## 1. Head-to-Head Comparison (B_dr_v8 vs A_sym_v8)

| Fault | Config | N | A_sym_v8 Success | B_dr_v8 Success | Δ Success (%p) | A Drop (%) | B Drop (%) | A Push (mm) | B Push (mm) | A Max Stall (s) | B Max Stall (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ideal | off | 36 | 88.9% (32/36) | 80.6% (29/36) | -8.3 | 0.0% | 2.8% | 10.99 | 10.94 | 0.12 | 0.28 |
| ideal | on | 36 | 88.9% (32/36) | 55.6% (20/36) | -33.3 | 5.6% | 16.7% | 1.95 | 2.69 | 0.10 | 1.30 |
| occ_real | off | 36 | 33.3% (12/36) | 36.1% (13/36) | +2.8 | 16.7% | 22.2% | 13.39 | 16.27 | 2.29 | 0.93 |
| occ_real | on | 36 | 50.0% (18/36) | 58.3% (21/36) | +8.3 | 27.8% | 11.1% | 7.40 | 12.61 | 1.35 | 0.92 |
| bias_10mm | off | 36 | 16.7% (6/36) | 36.1% (13/36) | +19.4 | 33.3% | 13.9% | 46.75 | 55.78 | 1.22 | 0.21 |
| bias_10mm | on | 36 | 55.6% (20/36) | 72.2% (26/36) | +16.7 | 27.8% | 11.1% | 6.04 | 7.70 | 0.21 | 0.47 |
| deadband_0.02 | off | 36 | 0.0% (0/36) | 0.0% (0/36) | +0.0 | 5.6% | 11.1% | 7.24 | 4.27 | 15.80 | 15.15 |
| deadband_0.02 | on | 36 | 61.1% (22/36) | 75.0% (27/36) | +13.9 | 11.1% | 8.3% | 2.14 | 3.01 | 0.93 | 0.98 |
| day1_no_servo | off | 36 | 36.1% (13/36) | 36.1% (13/36) | +0.0 | 13.9% | 19.4% | 12.98 | 16.17 | 2.99 | 1.64 |
| day1_no_servo | on | 36 | 63.9% (23/36) | 52.8% (19/36) | -11.1 | 8.3% | 13.9% | 6.34 | 7.08 | 2.07 | 0.75 |
| day1 | off | 36 | 0.0% (0/36) | 0.0% (0/36) | +0.0 | 0.0% | 0.0% | 1.20 | 0.31 | 19.64 | 23.39 |
| day1 | on | 36 | 30.6% (11/36) | 52.8% (19/36) | +22.2 | 30.6% | 30.6% | 7.33 | 6.82 | 2.53 | 2.51 |

## 2. Full Cell Breakdown (Policy × Fault × Config)

| Policy | Fault | Config | N | Success | 1st Grasp | Drop (end) | Drop (any) | Push (mm) | Max Stall (s) | Retry | Visible | Time-to-Succ (s) | End Reasons |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| A_sym_v8 | ideal | off | 36 | 88.9% (32/36) | 100.0% | 0.0% | 16.7% | 10.99 | 0.12 | 0.00 | 100.0% | 11.05 | `{'success': 32, 'out_of_area': 2, 'timeout_carrying': 2}` |
| B_dr_v8 | ideal | off | 36 | 80.6% (29/36) | 97.2% | 2.8% | 33.3% | 10.94 | 0.28 | 0.00 | 100.0% | 11.63 | `{'success': 29, 'out_of_area': 2, 'timeout_carrying': 2, 'outside_goal': 1, 'dropped': 1, 'timeout_not_released': 1}` |
| A_sym_v8 | ideal | on | 36 | 88.9% (32/36) | 100.0% | 5.6% | 11.1% | 1.95 | 0.10 | 0.00 | 100.0% | 9.74 | `{'success': 32, 'lift_fail': 2, 'dropped': 2}` |
| B_dr_v8 | ideal | on | 36 | 55.6% (20/36) | 100.0% | 16.7% | 44.4% | 2.69 | 1.30 | 0.08 | 100.0% | 10.26 | `{'success': 20, 'out_of_area': 3, 'outside_goal': 5, 'dropped': 6, 'lift_fail': 2}` |
| A_sym_v8 | occ_real | off | 36 | 33.3% (12/36) | 100.0% | 16.7% | 22.2% | 13.39 | 2.29 | 0.11 | 15.0% | 10.39 | `{'success': 12, 'outside_goal': 10, 'timeout_carrying': 2, 'lift_fail': 2, 'dropped': 6, 'grasp_fail': 2, 'timeout_not_released': 2}` |
| B_dr_v8 | occ_real | off | 36 | 36.1% (13/36) | 100.0% | 22.2% | 63.9% | 16.27 | 0.93 | 0.42 | 11.3% | 12.92 | `{'out_of_area': 3, 'success': 13, 'timeout_carrying': 6, 'dropped': 8, 'outside_goal': 2, 'timeout_not_released': 4}` |
| A_sym_v8 | occ_real | on | 36 | 50.0% (18/36) | 100.0% | 27.8% | 38.9% | 7.40 | 1.35 | 0.06 | 18.0% | 11.08 | `{'success': 18, 'outside_goal': 8, 'dropped': 10}` |
| B_dr_v8 | occ_real | on | 36 | 58.3% (21/36) | 97.2% | 11.1% | 44.4% | 12.61 | 0.92 | 0.39 | 20.4% | 11.19 | `{'success': 21, 'timeout_carrying': 5, 'dropped': 4, 'lift_fail': 1, 'grasp_fail': 1, 'timeout_not_released': 2, 'out_of_area': 2}` |
| A_sym_v8 | bias_10mm | off | 36 | 16.7% (6/36) | 83.3% | 33.3% | 33.3% | 46.75 | 1.22 | 0.44 | 100.0% | 8.82 | `{'success': 6, 'dropped': 12, 'timeout_not_released': 2, 'grasp_fail': 10, 'outside_goal': 4, 'timeout_carrying': 2}` |
| B_dr_v8 | bias_10mm | off | 36 | 36.1% (13/36) | 72.2% | 13.9% | 30.6% | 55.78 | 0.21 | 0.06 | 100.0% | 10.88 | `{'success': 13, 'outside_goal': 8, 'grasp_fail': 6, 'dropped': 5, 'timeout_carrying': 2, 'lift_fail': 1, 'out_of_area': 1}` |
| A_sym_v8 | bias_10mm | on | 36 | 55.6% (20/36) | 88.9% | 27.8% | 50.0% | 6.04 | 0.21 | 0.17 | 100.0% | 9.99 | `{'dropped': 10, 'success': 20, 'outside_goal': 2, 'timeout_carrying': 4}` |
| B_dr_v8 | bias_10mm | on | 36 | 72.2% (26/36) | 97.2% | 11.1% | 36.1% | 7.70 | 0.47 | 0.03 | 100.0% | 12.73 | `{'success': 26, 'dropped': 4, 'out_of_area': 2, 'timeout_carrying': 1, 'outside_goal': 2, 'timeout_not_released': 1}` |
| A_sym_v8 | deadband_0.02 | off | 36 | 0.0% (0/36) | 94.4% | 5.6% | 5.6% | 7.24 | 15.80 | 0.67 | 100.0% | - | `{'timeout_carrying': 24, 'grasp_fail': 4, 'lift_fail': 4, 'out_of_area': 2, 'dropped': 2}` |
| B_dr_v8 | deadband_0.02 | off | 36 | 0.0% (0/36) | 86.1% | 11.1% | 16.7% | 4.27 | 15.15 | 0.00 | 100.0% | - | `{'grasp_fail': 5, 'timeout_carrying': 21, 'lift_fail': 3, 'dropped': 4, 'outside_goal': 1, 'timeout_not_released': 2}` |
| A_sym_v8 | deadband_0.02 | on | 36 | 61.1% (22/36) | 100.0% | 11.1% | 38.9% | 2.14 | 0.93 | 0.11 | 100.0% | 13.97 | `{'timeout_carrying': 8, 'success': 22, 'dropped': 4, 'outside_goal': 2}` |
| B_dr_v8 | deadband_0.02 | on | 36 | 75.0% (27/36) | 100.0% | 8.3% | 50.0% | 3.01 | 0.98 | 0.03 | 100.0% | 15.04 | `{'success': 27, 'out_of_area': 4, 'dropped': 3, 'timeout_carrying': 2}` |
| A_sym_v8 | day1_no_servo | off | 36 | 36.1% (13/36) | 100.0% | 13.9% | 22.2% | 12.98 | 2.99 | 0.17 | 11.0% | 9.97 | `{'success': 13, 'outside_goal': 17, 'timeout_not_released': 1, 'dropped': 5}` |
| B_dr_v8 | day1_no_servo | off | 36 | 36.1% (13/36) | 100.0% | 19.4% | 50.0% | 16.17 | 1.64 | 0.47 | 11.0% | 12.11 | `{'success': 13, 'timeout_carrying': 4, 'timeout_not_released': 2, 'dropped': 7, 'outside_goal': 9, 'out_of_area': 1}` |
| A_sym_v8 | day1_no_servo | on | 36 | 63.9% (23/36) | 100.0% | 8.3% | 11.1% | 6.34 | 2.07 | 1.17 | 17.0% | 9.89 | `{'success': 23, 'outside_goal': 9, 'dropped': 3, 'timeout_carrying': 1}` |
| B_dr_v8 | day1_no_servo | on | 36 | 52.8% (19/36) | 100.0% | 13.9% | 38.9% | 7.08 | 0.75 | 4.14 | 18.8% | 12.27 | `{'success': 19, 'out_of_area': 5, 'dropped': 5, 'timeout_not_released': 3, 'lift_fail': 1, 'outside_goal': 3}` |
| A_sym_v8 | day1 | off | 36 | 0.0% (0/36) | 11.1% | 0.0% | 0.0% | 1.20 | 19.64 | 0.00 | 70.5% | - | `{'grasp_fail': 32, 'lift_fail': 4}` |
| B_dr_v8 | day1 | off | 36 | 0.0% (0/36) | 0.0% | 0.0% | 0.0% | 0.31 | 23.39 | 0.19 | 86.6% | - | `{'grasp_fail': 36}` |
| A_sym_v8 | day1 | on | 36 | 30.6% (11/36) | 100.0% | 30.6% | 50.0% | 7.33 | 2.53 | 0.33 | 14.2% | 16.51 | `{'success': 11, 'dropped': 11, 'timeout_carrying': 7, 'outside_goal': 3, 'lift_fail': 1, 'grasp_fail': 2, 'out_of_area': 1}` |
| B_dr_v8 | day1 | on | 36 | 52.8% (19/36) | 100.0% | 30.6% | 38.9% | 6.82 | 2.51 | 0.31 | 14.7% | 15.57 | `{'success': 19, 'dropped': 11, 'outside_goal': 2, 'grasp_fail': 1, 'timeout_carrying': 2, 'timeout_not_released': 1}` |

## 3. Marginal Success Rate by Start Coordinate (x, y, yaw_deg)

| Axis | Value | ideal+off (A/B) | occ_real+off (A/B) | occ_real+on (A/B) | day1_no_servo+off (A/B) | day1+on (A/B) |
|---|---:|---:|---:|---:|---:|---:|
| x | 0.27 | 100.0% / 83.3% | 16.7% / 33.3% | 66.7% / 50.0% | 33.3% / 50.0% | 25.0% / 41.7% |
| x | 0.3 | 83.3% / 75.0% | 50.0% / 41.7% | 33.3% / 66.7% | 33.3% / 41.7% | 66.7% / 66.7% |
| x | 0.33 | 83.3% / 83.3% | 33.3% / 33.3% | 50.0% / 58.3% | 41.7% / 16.7% | 0.0% / 50.0% |
| y | -0.06 | 100.0% / 75.0% | 50.0% / 25.0% | 83.3% / 58.3% | 66.7% / 16.7% | 50.0% / 83.3% |
| y | 0.0 | 100.0% / 91.7% | 16.7% / 41.7% | 33.3% / 58.3% | 16.7% / 58.3% | 16.7% / 50.0% |
| y | 0.06 | 66.7% / 75.0% | 33.3% / 41.7% | 33.3% / 58.3% | 25.0% / 33.3% | 25.0% / 25.0% |
| yaw_deg | 0 | 100.0% / 83.3% | 55.6% / 50.0% | 33.3% / 61.1% | 33.3% / 33.3% | 16.7% / 61.1% |
| yaw_deg | 45 | 77.8% / 77.8% | 11.1% / 22.2% | 66.7% / 55.6% | 38.9% / 38.9% | 44.4% / 44.4% |
