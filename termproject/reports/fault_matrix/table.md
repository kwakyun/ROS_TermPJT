# Fault Matrix Results (A8)

- Total episodes: `2511` | Run: `A_sym_v8` | Quick: `False` | Elapsed: `1942.1 s`
- Starts: x=[0.27, 0.3, 0.33], y=[-0.06, 0.0, 0.06], yaw_deg=[0, 30, 45]
- Note: `bias_max_mm` 단독 시험은 `bias_start_m=0.0339`, `loss_dist_m=0.0`, `bias_dir=+x` 로 소실 없이 편향만 주입함. `occ_real`, `occ_sim_render`, `day1`, `day1_no_servo` 는 `bias_max_m=None` 을 명시해 `occlusion_model.yaml` 값을 그대로 반영함.

## 1. Single Faults × {off, on}

| Fault | Config | N | Success | 1st Grasp | Retry | Max Stall (s) | Push (mm) | Visible | End Reasons |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| ideal (none / bias=0 / db=0 / default) | off | 81 | 92.6% (75/81) | 100.0% | 0.00 | 0.30 | 10.72 | 100.0% | `{'success': 75, 'out_of_area': 3, 'timeout_carrying': 3}` |
| ideal (none / bias=0 / db=0 / default) | on | 81 | 88.9% (72/81) | 100.0% | 0.00 | 0.15 | 2.33 | 100.0% | `{'success': 72, 'out_of_area': 3, 'timeout_carrying': 3, 'dropped': 3}` |
| occlusion=sim_render | off | 81 | 77.8% (63/81) | 100.0% | 0.00 | 0.33 | 7.90 | 5.3% | `{'success': 63, 'dropped': 15, 'out_of_area': 3}` |
| occlusion=sim_render | on | 81 | 92.6% (75/81) | 100.0% | 0.63 | 0.10 | 4.82 | 6.1% | `{'success': 75, 'dropped': 6}` |
| occlusion=real | off | 81 | 40.7% (33/81) | 100.0% | 0.15 | 1.99 | 13.65 | 14.9% | `{'success': 33, 'dropped': 12, 'outside_goal': 21, 'timeout_carrying': 3, 'lift_fail': 3, 'out_of_area': 3, 'grasp_fail': 3, 'timeout_not_released': 3}` |
| occlusion=real | on | 81 | 70.4% (57/81) | 100.0% | 0.04 | 1.15 | 7.84 | 19.7% | `{'outside_goal': 15, 'success': 57, 'dropped': 6, 'timeout_not_released': 3}` |
| bias_max_mm=5 | off | 81 | 66.7% (54/81) | 100.0% | 0.37 | 0.00 | 22.71 | 100.0% | `{'success': 54, 'dropped': 18, 'timeout_carrying': 6, 'grasp_fail': 3}` |
| bias_max_mm=5 | on | 81 | 85.2% (69/81) | 100.0% | 0.00 | 0.16 | 4.22 | 100.0% | `{'success': 69, 'dropped': 3, 'timeout_carrying': 6, 'out_of_area': 3}` |
| bias_max_mm=10 | off | 81 | 25.9% (21/81) | 81.5% | 0.41 | 0.86 | 54.45 | 100.0% | `{'grasp_fail': 21, 'success': 21, 'timeout_carrying': 6, 'dropped': 24, 'timeout_not_released': 3, 'outside_goal': 6}` |
| bias_max_mm=10 | on | 81 | 44.4% (36/81) | 96.3% | 0.63 | 1.03 | 6.59 | 100.0% | `{'outside_goal': 12, 'dropped': 24, 'success': 36, 'lift_fail': 3, 'timeout_carrying': 3, 'out_of_area': 3}` |
| deadband_rad=0.02 | off | 81 | 0.0% (0/81) | 96.3% | 0.44 | 16.37 | 7.47 | 100.0% | `{'timeout_carrying': 54, 'lift_fail': 12, 'grasp_fail': 6, 'out_of_area': 3, 'timeout_not_released': 3, 'dropped': 3}` |
| deadband_rad=0.02 | on | 81 | 55.6% (45/81) | 100.0% | 0.00 | 1.22 | 3.38 | 100.0% | `{'success': 45, 'timeout_not_released': 3, 'dropped': 21, 'timeout_carrying': 9, 'outside_goal': 3}` |
| deadband_rad=0.04 | off | 81 | 0.0% (0/81) | 11.1% | 0.07 | 21.38 | 0.60 | 100.0% | `{'grasp_fail': 72, 'lift_fail': 9}` |
| deadband_rad=0.04 | on | 81 | 37.0% (30/81) | 100.0% | 0.00 | 1.68 | 4.34 | 100.0% | `{'timeout_carrying': 15, 'timeout_not_released': 9, 'success': 30, 'out_of_area': 6, 'dropped': 18, 'outside_goal': 3}` |
| gripper_close_s=1.2 | off | 81 | 81.5% (66/81) | 100.0% | 0.00 | 0.88 | 11.67 | 100.0% | `{'success': 66, 'lift_fail': 3, 'timeout_carrying': 9, 'out_of_area': 3}` |
| gripper_close_s=1.2 | on | 81 | 88.9% (72/81) | 100.0% | 0.00 | 0.17 | 2.33 | 100.0% | `{'success': 72, 'dropped': 9}` |

## 2. Combo Faults × 5 Plan A Configs

| Fault | Config | N | Success | 1st Grasp | Retry | Max Stall (s) | Push (mm) | Visible | End Reasons |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| day1 | off | 81 | 0.0% (0/81) | 11.1% | 0.00 | 19.92 | 1.39 | 70.4% | `{'grasp_fail': 73, 'lift_fail': 8}` |
| day1 | on | 81 | 30.9% (25/81) | 100.0% | 0.69 | 1.95 | 8.35 | 13.8% | `{'timeout_carrying': 12, 'lift_fail': 1, 'success': 25, 'dropped': 32, 'timeout_not_released': 4, 'outside_goal': 5, 'grasp_fail': 1, 'out_of_area': 1}` |
| day1 | on_no_trim | 81 | 0.0% (0/81) | 13.6% | 0.15 | 20.18 | 0.27 | 70.1% | `{'grasp_fail': 70, 'lift_fail': 3, 'timeout_carrying': 7, 'outside_goal': 1}` |
| day1 | on_no_freeze | 81 | 30.9% (25/81) | 100.0% | 0.74 | 2.21 | 11.26 | 12.5% | `{'timeout_carrying': 9, 'dropped': 26, 'success': 25, 'outside_goal': 5, 'timeout_not_released': 8, 'lift_fail': 3, 'grasp_fail': 3, 'out_of_area': 2}` |
| day1 | on_no_hold | 81 | 35.8% (29/81) | 100.0% | 0.72 | 2.57 | 9.38 | 14.1% | `{'grasp_fail': 2, 'success': 29, 'dropped': 25, 'timeout_carrying': 10, 'outside_goal': 7, 'timeout_not_released': 2, 'lift_fail': 2, 'out_of_area': 4}` |
| day1_no_occ | off | 81 | 0.0% (0/81) | 12.3% | 0.00 | 19.84 | 0.74 | 100.0% | `{'grasp_fail': 71, 'timeout_not_released': 2, 'lift_fail': 7, 'timeout_carrying': 1}` |
| day1_no_occ | on | 81 | 29.6% (24/81) | 100.0% | 0.09 | 2.15 | 4.25 | 98.0% | `{'timeout_carrying': 25, 'success': 24, 'dropped': 21, 'timeout_not_released': 4, 'lift_fail': 2, 'outside_goal': 3, 'out_of_area': 2}` |
| day1_no_occ | on_no_trim | 81 | 0.0% (0/81) | 13.6% | 0.16 | 20.54 | 0.27 | 100.0% | `{'grasp_fail': 70, 'lift_fail': 8, 'timeout_carrying': 1, 'dropped': 2}` |
| day1_no_occ | on_no_freeze | 81 | 34.6% (28/81) | 100.0% | 0.09 | 1.52 | 4.80 | 99.0% | `{'timeout_carrying': 24, 'success': 28, 'dropped': 20, 'out_of_area': 3, 'outside_goal': 2, 'timeout_not_released': 2, 'lift_fail': 2}` |
| day1_no_occ | on_no_hold | 81 | 18.5% (15/81) | 100.0% | 0.28 | 2.11 | 5.74 | 97.7% | `{'timeout_carrying': 25, 'success': 15, 'dropped': 30, 'lift_fail': 3, 'outside_goal': 1, 'timeout_not_released': 3, 'out_of_area': 4}` |
| day1_no_servo | off | 81 | 45.7% (37/81) | 100.0% | 0.33 | 2.33 | 13.20 | 11.7% | `{'outside_goal': 30, 'success': 37, 'timeout_carrying': 1, 'dropped': 8, 'timeout_not_released': 2, 'lift_fail': 2, 'grasp_fail': 1}` |
| day1_no_servo | on | 81 | 64.2% (52/81) | 100.0% | 0.48 | 1.80 | 6.83 | 16.4% | `{'outside_goal': 22, 'success': 52, 'dropped': 3, 'grasp_fail': 1, 'timeout_carrying': 1, 'lift_fail': 1, 'timeout_not_released': 1}` |
| day1_no_servo | on_no_trim | 81 | 63.0% (51/81) | 100.0% | 0.05 | 1.91 | 6.69 | 16.9% | `{'outside_goal': 22, 'success': 51, 'dropped': 7, 'timeout_carrying': 1}` |
| day1_no_servo | on_no_freeze | 81 | 55.6% (45/81) | 100.0% | 0.27 | 2.40 | 10.13 | 14.7% | `{'outside_goal': 25, 'success': 45, 'dropped': 4, 'grasp_fail': 4, 'timeout_carrying': 1, 'timeout_not_released': 1, 'lift_fail': 1}` |
| day1_no_servo | on_no_hold | 81 | 53.1% (43/81) | 100.0% | 0.48 | 1.48 | 10.79 | 17.4% | `{'success': 43, 'outside_goal': 18, 'dropped': 11, 'timeout_not_released': 3, 'lift_fail': 1, 'timeout_carrying': 2, 'out_of_area': 3}` |

## 3. Single Fault Impact Ranking (vs ideal+off)

- Baseline `ideal + off`: **92.6%** | `ideal + on`: **88.9%**

| Rank | Fault | off Success | Drop vs ideal+off (%p) | on Success | Plan A Recovery (%p) | off Max Stall (s) | off Push (mm) |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | deadband_0.02 | 0.0% | 92.6 | 55.6% | +55.6 | 16.37 | 7.47 |
| 2 | deadband_0.04 | 0.0% | 92.6 | 37.0% | +37.0 | 21.38 | 0.60 |
| 3 | bias_10mm | 25.9% | 66.7 | 44.4% | +18.5 | 0.86 | 54.45 |
| 4 | occ_real | 40.7% | 51.9 | 70.4% | +29.6 | 1.99 | 13.65 |
| 5 | bias_5mm | 66.7% | 25.9 | 85.2% | +18.5 | 0.00 | 22.71 |
| 6 | occ_sim_render | 77.8% | 14.8 | 92.6% | +14.8 | 0.33 | 7.90 |
| 7 | close_1.2s | 81.5% | 11.1 | 88.9% | +7.4 | 0.88 | 11.67 |

## 4. Plan A Feature Contribution (on - on_no_X, %p)

| Combo Fault | off | on | on_no_trim (drop %p) | on_no_freeze (drop %p) | on_no_hold (drop %p) |
|---|---:|---:|---:|---:|---:|
| day1 | 0.0% | 30.9% | 0.0% (+30.9) | 30.9% (+0.0) | 35.8% (-4.9) |
| day1_no_occ | 0.0% | 29.6% | 0.0% (+29.6) | 34.6% (-4.9) | 18.5% (+11.1) |
| day1_no_servo | 45.7% | 64.2% | 63.0% (+1.2) | 55.6% (+8.6) | 53.1% (+11.1) |

## 5. Start Boundary Vulnerability (marginal success by x, y, yaw_deg)

| Axis | Value | ideal+off | occ_real+off | deadband_0.02+off | day1+off | day1+on | day1_no_servo+off |
|---|---:|---:|---:|---:|---:|---:|---:|
| x | 0.27 | 100.0% | 33.3% | 0.0% | 0.0% | 48.1% | 37.0% |
| x | 0.3 | 88.9% | 44.4% | 0.0% | 0.0% | 33.3% | 51.9% |
| x | 0.33 | 88.9% | 44.4% | 0.0% | 0.0% | 11.1% | 48.1% |
| y | -0.06 | 100.0% | 55.6% | 0.0% | 0.0% | 48.1% | 55.6% |
| y | 0.0 | 100.0% | 22.2% | 0.0% | 0.0% | 25.9% | 37.0% |
| y | 0.06 | 77.8% | 44.4% | 0.0% | 0.0% | 18.5% | 44.4% |
| yaw_deg | 0 | 100.0% | 55.6% | 0.0% | 0.0% | 7.4% | 33.3% |
| yaw_deg | 30 | 100.0% | 55.6% | 0.0% | 0.0% | 48.1% | 59.3% |
| yaw_deg | 45 | 77.8% | 11.1% | 0.0% | 0.0% | 37.0% | 44.4% |

## 6. Failure Reason Distribution (end_reason & grouped buckets)

| Cell | N | Success | Stall/Timeout (`grasp_fail`/`lift_fail`/`timeout_*`) | Push/Outside (`out_of_area`/`outside_goal`) | Dropped (`dropped`) | Raw Breakdown |
|---|---:|---:|---:|---:|---:|---|
| ideal__off | 81 | 75 (92.6%) | 3 (3.7%) | 3 (3.7%) | 0 (0.0%) | `{'success': 75, 'out_of_area': 3, 'timeout_carrying': 3}` |
| ideal__on | 81 | 72 (88.9%) | 3 (3.7%) | 3 (3.7%) | 3 (3.7%) | `{'success': 72, 'out_of_area': 3, 'timeout_carrying': 3, 'dropped': 3}` |
| occ_sim_render__off | 81 | 63 (77.8%) | 0 (0.0%) | 3 (3.7%) | 15 (18.5%) | `{'success': 63, 'dropped': 15, 'out_of_area': 3}` |
| occ_sim_render__on | 81 | 75 (92.6%) | 0 (0.0%) | 0 (0.0%) | 6 (7.4%) | `{'success': 75, 'dropped': 6}` |
| occ_real__off | 81 | 33 (40.7%) | 12 (14.8%) | 24 (29.6%) | 12 (14.8%) | `{'success': 33, 'dropped': 12, 'outside_goal': 21, 'timeout_carrying': 3, 'lift_fail': 3, 'out_of_area': 3, 'grasp_fail': 3, 'timeout_not_released': 3}` |
| occ_real__on | 81 | 57 (70.4%) | 3 (3.7%) | 15 (18.5%) | 6 (7.4%) | `{'outside_goal': 15, 'success': 57, 'dropped': 6, 'timeout_not_released': 3}` |
| bias_5mm__off | 81 | 54 (66.7%) | 9 (11.1%) | 0 (0.0%) | 18 (22.2%) | `{'success': 54, 'dropped': 18, 'timeout_carrying': 6, 'grasp_fail': 3}` |
| bias_5mm__on | 81 | 69 (85.2%) | 6 (7.4%) | 3 (3.7%) | 3 (3.7%) | `{'success': 69, 'dropped': 3, 'timeout_carrying': 6, 'out_of_area': 3}` |
| bias_10mm__off | 81 | 21 (25.9%) | 30 (37.0%) | 6 (7.4%) | 24 (29.6%) | `{'grasp_fail': 21, 'success': 21, 'timeout_carrying': 6, 'dropped': 24, 'timeout_not_released': 3, 'outside_goal': 6}` |
| bias_10mm__on | 81 | 36 (44.4%) | 6 (7.4%) | 15 (18.5%) | 24 (29.6%) | `{'outside_goal': 12, 'dropped': 24, 'success': 36, 'lift_fail': 3, 'timeout_carrying': 3, 'out_of_area': 3}` |
| deadband_0.02__off | 81 | 0 (0.0%) | 75 (92.6%) | 3 (3.7%) | 3 (3.7%) | `{'timeout_carrying': 54, 'lift_fail': 12, 'grasp_fail': 6, 'out_of_area': 3, 'timeout_not_released': 3, 'dropped': 3}` |
| deadband_0.02__on | 81 | 45 (55.6%) | 12 (14.8%) | 3 (3.7%) | 21 (25.9%) | `{'success': 45, 'timeout_not_released': 3, 'dropped': 21, 'timeout_carrying': 9, 'outside_goal': 3}` |
| deadband_0.04__off | 81 | 0 (0.0%) | 81 (100.0%) | 0 (0.0%) | 0 (0.0%) | `{'grasp_fail': 72, 'lift_fail': 9}` |
| deadband_0.04__on | 81 | 30 (37.0%) | 24 (29.6%) | 9 (11.1%) | 18 (22.2%) | `{'timeout_carrying': 15, 'timeout_not_released': 9, 'success': 30, 'out_of_area': 6, 'dropped': 18, 'outside_goal': 3}` |
| close_1.2s__off | 81 | 66 (81.5%) | 12 (14.8%) | 3 (3.7%) | 0 (0.0%) | `{'success': 66, 'lift_fail': 3, 'timeout_carrying': 9, 'out_of_area': 3}` |
| close_1.2s__on | 81 | 72 (88.9%) | 0 (0.0%) | 0 (0.0%) | 9 (11.1%) | `{'success': 72, 'dropped': 9}` |
| day1__off | 81 | 0 (0.0%) | 81 (100.0%) | 0 (0.0%) | 0 (0.0%) | `{'grasp_fail': 73, 'lift_fail': 8}` |
| day1__on | 81 | 25 (30.9%) | 18 (22.2%) | 6 (7.4%) | 32 (39.5%) | `{'timeout_carrying': 12, 'lift_fail': 1, 'success': 25, 'dropped': 32, 'timeout_not_released': 4, 'outside_goal': 5, 'grasp_fail': 1, 'out_of_area': 1}` |
| day1__on_no_trim | 81 | 0 (0.0%) | 80 (98.8%) | 1 (1.2%) | 0 (0.0%) | `{'grasp_fail': 70, 'lift_fail': 3, 'timeout_carrying': 7, 'outside_goal': 1}` |
| day1__on_no_freeze | 81 | 25 (30.9%) | 23 (28.4%) | 7 (8.6%) | 26 (32.1%) | `{'timeout_carrying': 9, 'dropped': 26, 'success': 25, 'outside_goal': 5, 'timeout_not_released': 8, 'lift_fail': 3, 'grasp_fail': 3, 'out_of_area': 2}` |
| day1__on_no_hold | 81 | 29 (35.8%) | 16 (19.8%) | 11 (13.6%) | 25 (30.9%) | `{'grasp_fail': 2, 'success': 29, 'dropped': 25, 'timeout_carrying': 10, 'outside_goal': 7, 'timeout_not_released': 2, 'lift_fail': 2, 'out_of_area': 4}` |
| day1_no_occ__off | 81 | 0 (0.0%) | 81 (100.0%) | 0 (0.0%) | 0 (0.0%) | `{'grasp_fail': 71, 'timeout_not_released': 2, 'lift_fail': 7, 'timeout_carrying': 1}` |
| day1_no_occ__on | 81 | 24 (29.6%) | 31 (38.3%) | 5 (6.2%) | 21 (25.9%) | `{'timeout_carrying': 25, 'success': 24, 'dropped': 21, 'timeout_not_released': 4, 'lift_fail': 2, 'outside_goal': 3, 'out_of_area': 2}` |
| day1_no_occ__on_no_trim | 81 | 0 (0.0%) | 79 (97.5%) | 0 (0.0%) | 2 (2.5%) | `{'grasp_fail': 70, 'lift_fail': 8, 'timeout_carrying': 1, 'dropped': 2}` |
| day1_no_occ__on_no_freeze | 81 | 28 (34.6%) | 28 (34.6%) | 5 (6.2%) | 20 (24.7%) | `{'timeout_carrying': 24, 'success': 28, 'dropped': 20, 'out_of_area': 3, 'outside_goal': 2, 'timeout_not_released': 2, 'lift_fail': 2}` |
| day1_no_occ__on_no_hold | 81 | 15 (18.5%) | 31 (38.3%) | 5 (6.2%) | 30 (37.0%) | `{'timeout_carrying': 25, 'success': 15, 'dropped': 30, 'lift_fail': 3, 'outside_goal': 1, 'timeout_not_released': 3, 'out_of_area': 4}` |
| day1_no_servo__off | 81 | 37 (45.7%) | 6 (7.4%) | 30 (37.0%) | 8 (9.9%) | `{'outside_goal': 30, 'success': 37, 'timeout_carrying': 1, 'dropped': 8, 'timeout_not_released': 2, 'lift_fail': 2, 'grasp_fail': 1}` |
| day1_no_servo__on | 81 | 52 (64.2%) | 4 (4.9%) | 22 (27.2%) | 3 (3.7%) | `{'outside_goal': 22, 'success': 52, 'dropped': 3, 'grasp_fail': 1, 'timeout_carrying': 1, 'lift_fail': 1, 'timeout_not_released': 1}` |
| day1_no_servo__on_no_trim | 81 | 51 (63.0%) | 1 (1.2%) | 22 (27.2%) | 7 (8.6%) | `{'outside_goal': 22, 'success': 51, 'dropped': 7, 'timeout_carrying': 1}` |
| day1_no_servo__on_no_freeze | 81 | 45 (55.6%) | 7 (8.6%) | 25 (30.9%) | 4 (4.9%) | `{'outside_goal': 25, 'success': 45, 'dropped': 4, 'grasp_fail': 4, 'timeout_carrying': 1, 'timeout_not_released': 1, 'lift_fail': 1}` |
| day1_no_servo__on_no_hold | 81 | 43 (53.1%) | 6 (7.4%) | 21 (25.9%) | 11 (13.6%) | `{'success': 43, 'outside_goal': 18, 'dropped': 11, 'timeout_not_released': 3, 'lift_fail': 1, 'timeout_carrying': 2, 'out_of_area': 3}` |
