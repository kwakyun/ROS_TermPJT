# Policy Probe Summary Tables (W5: P1~P4)

## P1: Post-Empty-Close State Injection (remaining 22 s, servo faults off)

| Condition | Push (mm) | N | Open Rate | Reclose Rate | Mean Reclose | Retry Grasp | Success | Vis % | End Reasons |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| always_visible | 10 | 10 | 1.00 | 0.00 | 0.00 | 1.00 | 10/10 (100.0%) | 100.0% | `{'success': 10}` |
| always_visible | 20 | 10 | 1.00 | 0.80 | 6.40 | 0.30 | 0/10 (0.0%) | 99.6% | `{'grasp_fail': 9, 'lift_fail': 1}` |
| always_visible | all | 20 | 1.00 | 0.40 | 3.20 | 0.65 | 10/20 (50.0%) | 99.8% | `{'success': 10, 'grasp_fail': 9, 'lift_fail': 1}` |
| a4_occlusion | 10 | 10 | 1.00 | 1.00 | 1.00 | 1.00 | 10/10 (100.0%) | 5.3% | `{'success': 10}` |
| a4_occlusion | 20 | 10 | 1.00 | 1.00 | 4.40 | 0.00 | 0/10 (0.0%) | 15.8% | `{'grasp_fail': 8, 'out_of_area': 2}` |
| a4_occlusion | all | 20 | 1.00 | 1.00 | 2.70 | 0.50 | 10/20 (50.0%) | 10.5% | `{'success': 10, 'grasp_fail': 8, 'out_of_area': 2}` |
| always_hidden | 10 | 10 | 1.00 | 1.00 | 1.00 | 1.00 | 10/10 (100.0%) | 0.0% | `{'success': 10}` |
| always_hidden | 20 | 10 | 1.00 | 1.00 | 1.00 | 0.00 | 0/10 (0.0%) | 0.0% | `{'grasp_fail': 10}` |
| always_hidden | all | 20 | 1.00 | 1.00 | 1.00 | 0.50 | 10/20 (50.0%) | 0.0% | `{'success': 10, 'grasp_fail': 10}` |

### P1 Auxiliary Controls (Plan A Adapter On / Contact-Free gp_z=0.028 m)

| Condition | Push (mm) | N | Reclose Rate | Retry Grasp | Success | Vis % | End Reasons |
|---|---:|---:|---:|---:|---:|---:|---|
| a4_occlusion+planA | 10 | 10 | 1.00 | 1.00 | 0/10 (0.0%) | 1.1% | `{'outside_goal': 10}` |
| a4_occlusion+planA | 20 | 10 | 1.00 | 0.60 | 0/10 (0.0%) | 16.6% | `{'grasp_fail': 8, 'timeout_not_released': 1, 'timeout_carrying': 1}` |
| a4_occlusion+planA | all | 20 | 1.00 | 0.80 | 0/20 (0.0%) | 8.8% | `{'outside_goal': 10, 'grasp_fail': 8, 'timeout_not_released': 1, 'timeout_carrying': 1}` |
| always_visible_gpz28 | all | 10 | 0.60 | 0.50 | 4/10 (40.0%) | 97.6% | `{'success': 4, 'timeout_carrying': 1, 'grasp_fail': 5}` |
| a4_occlusion_gpz28 | all | 10 | 1.00 | 0.80 | 5/10 (50.0%) | 5.7% | `{'success': 5, 'grasp_fail': 4, 'lift_fail': 1}` |
| always_hidden_gpz28 | all | 10 | 1.00 | 0.50 | 5/10 (50.0%) | 0.0% | `{'success': 5, 'grasp_fail': 5}` |

## P2: Policy Sensitivity & Gripper Reopen Conditions

- Baseline action at P1 start (`est=[0.3257, 0.0005, 0.0077]`, `gp=[0.3199, 0.0001, 0.0150]`, `q_g=-0.084`, `grasped=0`, `closed_cmd=1`, `time_frac=0.733`): `[0.4131, 0.0181, 1.0, 0.0901, 0.2744]` (`a_grip=+0.274 > 0`, does NOT reopen)
- Lift threshold (`gp_z` sweep from 0.015 m while `est=[0.3257, 0.0005]`): reopens (`a_grip <= 0`) at **`gp_z >= 0.031 m`**

### P2 Consistent Semantic Perturbations (`build_observation`)

| Group | Setting | a_dx | a_dy | a_dz | a_dyaw | a_grip | Reopens (`a_grip <= 0`) |
|---|---|---:|---:|---:|---:|---:|---|
| baseline | P1_start (est=0.3257, gp_z=0.015, q_g=-0.084, closed=1) | +0.413 | +0.018 | +1.000 | +0.090 | +0.274 | False |
| cube_x | dx=-30.0mm (x=0.2899) | -0.119 | -0.053 | +1.000 | +0.041 | +1.000 | False |
| cube_x | dx=-20.0mm (x=0.2999) | -0.050 | -0.021 | +1.000 | +0.050 | +1.000 | False |
| cube_x | dx=-10.0mm (x=0.3099) | +0.147 | +0.004 | +1.000 | +0.069 | +1.000 | False |
| cube_x | dx=-5.0mm (x=0.3149) | +0.212 | +0.004 | +1.000 | +0.076 | +1.000 | False |
| cube_x | dx=+0.0mm (x=0.3199) | +0.240 | -0.001 | +1.000 | +0.086 | +0.989 | False |
| cube_x | dx=+5.7mm (x=0.3256) | +0.406 | +0.018 | +1.000 | +0.090 | +0.287 | False |
| cube_x | dx=+10.0mm (x=0.3299) | +0.772 | -0.016 | +1.000 | +0.120 | -0.311 | True |
| cube_x | dx=+15.0mm (x=0.3349) | +1.000 | -0.011 | +1.000 | +0.175 | -0.501 | True |
| cube_x | dx=+20.0mm (x=0.3399) | +1.000 | +0.000 | +1.000 | +0.248 | -0.754 | True |
| cube_x | dx=+30.0mm (x=0.3499) | +1.000 | +0.171 | +1.000 | +0.206 | -1.000 | True |
| cube_x | dx=+40.0mm (x=0.3599) | +1.000 | +0.293 | +1.000 | +0.075 | -1.000 | True |
| cube_x | dx=+60.0mm (x=0.3799) | +0.793 | +0.314 | +0.719 | -0.018 | -0.742 | True |
| cube_y | dy=-30mm (y=-0.0299) | +0.221 | -1.000 | +1.000 | +0.414 | +0.690 | False |
| cube_y | dy=-20mm (y=-0.0199) | +0.265 | -1.000 | +1.000 | +0.331 | +0.701 | False |
| cube_y | dy=-10mm (y=-0.0099) | +0.354 | -0.436 | +1.000 | +0.190 | +0.431 | False |
| cube_y | dy=+0mm (y=0.0001) | +0.421 | +0.015 | +1.000 | +0.090 | +0.281 | False |
| cube_y | dy=+10mm (y=0.0101) | +0.406 | +0.634 | +1.000 | +0.125 | -0.773 | True |
| cube_y | dy=+20mm (y=0.0201) | +0.354 | +0.861 | +1.000 | +0.111 | -1.000 | True |
| cube_y | dy=+30mm (y=0.0301) | +0.450 | +0.881 | +1.000 | +0.219 | -0.904 | True |
| cube_z | cube_z=0.0077m | +0.413 | +0.018 | +1.000 | +0.090 | +0.274 | False |
| cube_z | cube_z=0.0150m | +0.299 | +0.049 | +1.000 | +0.038 | +1.000 | False |
| cube_z | cube_z=0.0250m | +0.079 | +0.070 | +1.000 | +0.079 | +1.000 | False |
| cube_z | cube_z=0.0400m | -0.068 | +0.057 | +1.000 | +0.155 | +1.000 | False |
| cube_z | cube_z=0.0600m | -0.031 | +0.054 | +0.636 | -0.221 | +0.948 | False |
| grasped_25 | grasped=0 | +0.413 | +0.018 | +1.000 | +0.090 | +0.274 | False |
| grasped_25 | grasped=1 | +0.424 | -0.050 | +1.000 | +0.138 | +0.881 | False |
| closed_cmd_26 | grip_closed_cmd=1 | +0.413 | +0.018 | +1.000 | +0.090 | +0.274 | False |
| closed_cmd_26 | grip_closed_cmd=0 | +0.449 | -0.023 | +0.947 | +0.544 | -0.909 | True |
| time_frac_27 | time_frac=1.000 | +0.485 | -0.029 | +1.000 | +0.111 | -0.407 | True |
| time_frac_27 | time_frac=0.733 | +0.413 | +0.018 | +1.000 | +0.090 | +0.275 | False |
| time_frac_27 | time_frac=0.500 | +0.408 | +0.007 | +1.000 | +0.103 | +0.539 | False |
| time_frac_27 | time_frac=0.250 | +0.426 | +0.006 | +1.000 | +0.098 | +0.941 | False |
| time_frac_27 | time_frac=0.100 | +0.395 | +0.011 | +1.000 | +0.126 | +1.000 | False |
| time_frac_27 | time_frac=0.020 | +0.356 | +0.011 | +1.000 | +0.137 | +1.000 | False |
| gp_z_lift | gp_z=0.015m | +0.436 | +0.032 | +1.000 | +0.122 | +0.381 | False |
| gp_z_lift | gp_z=0.020m | +0.470 | +0.034 | +1.000 | +0.167 | +0.474 | False |
| gp_z_lift | gp_z=0.025m | +0.501 | +0.029 | +0.883 | +0.220 | +0.574 | False |
| gp_z_lift | gp_z=0.030m | +0.490 | +0.066 | +0.527 | +0.249 | +0.105 | False |
| gp_z_lift | gp_z=0.040m | +0.701 | +0.095 | -0.493 | +0.363 | -1.000 | True |
| gp_z_lift | gp_z=0.060m | +1.000 | -0.038 | -1.000 | +0.366 | -0.836 | True |
| gp_z_lift | gp_z=0.085m | +0.095 | +0.223 | -1.000 | +0.190 | -0.527 | True |
| q_gripper | q_grip=-0.084rad | +0.413 | +0.018 | +1.000 | +0.090 | +0.274 | False |
| q_gripper | q_grip=-0.050rad | +0.426 | +0.011 | +1.000 | +0.091 | +0.326 | False |
| q_gripper | q_grip=+0.000rad | +0.442 | -0.005 | +1.000 | +0.079 | +0.421 | False |
| q_gripper | q_grip=+0.100rad | +0.383 | +0.019 | +0.760 | +0.077 | +0.824 | False |
| q_gripper | q_grip=+0.200rad | +0.332 | +0.039 | +0.271 | +0.097 | +0.914 | False |
| q_gripper | q_grip=+0.350rad | +0.148 | +0.005 | +0.158 | +0.092 | +1.000 | False |
| q_gripper | q_grip=+0.550rad | +0.107 | +0.023 | +0.197 | +0.118 | +1.000 | False |

### P2 Isolated Raw Index Perturbations (`obs[idx]`)

| Group | Setting | a_dx | a_dy | a_dz | a_dyaw | a_grip | Reopens (`a_grip <= 0`) |
|---|---|---:|---:|---:|---:|---:|---|
| raw_11_x | obs[11]=0.2800 | +0.298 | +0.006 | +1.000 | +0.080 | +0.624 | False |
| raw_11_x | obs[11]=0.3030 | +0.333 | +0.018 | +1.000 | +0.086 | +0.466 | False |
| raw_11_x | obs[11]=0.3130 | +0.361 | +0.019 | +1.000 | +0.089 | +0.404 | False |
| raw_11_x | obs[11]=0.3200 | +0.387 | +0.019 | +1.000 | +0.090 | +0.344 | False |
| raw_11_x | obs[11]=0.3257 | +0.413 | +0.018 | +1.000 | +0.090 | +0.274 | False |
| raw_11_x | obs[11]=0.3400 | +0.498 | +0.015 | +1.000 | +0.083 | +0.015 | False |
| raw_11_x | obs[11]=0.3600 | +0.596 | +0.001 | +1.000 | +0.076 | -0.269 | True |
| raw_11_x | obs[11]=0.3900 | +0.641 | -0.025 | +1.000 | +0.098 | -0.529 | True |
| raw_12_y | obs[12]=-0.0300 | +0.397 | +0.014 | +1.000 | +0.091 | +0.379 | False |
| raw_12_y | obs[12]=-0.0100 | +0.407 | +0.015 | +1.000 | +0.089 | +0.312 | False |
| raw_12_y | obs[12]=+0.0005 | +0.413 | +0.018 | +1.000 | +0.090 | +0.274 | False |
| raw_12_y | obs[12]=+0.0100 | +0.417 | +0.022 | +1.000 | +0.092 | +0.246 | False |
| raw_12_y | obs[12]=+0.0300 | +0.425 | +0.025 | +1.000 | +0.096 | +0.196 | False |
| raw_13_z | obs[13]=0.0077 | +0.413 | +0.018 | +1.000 | +0.090 | +0.274 | False |
| raw_13_z | obs[13]=0.0150 | +0.346 | +0.028 | +1.000 | +0.064 | +0.539 | False |
| raw_13_z | obs[13]=0.0300 | +0.222 | +0.071 | +1.000 | +0.067 | +1.000 | False |
| raw_13_z | obs[13]=0.0600 | +0.045 | +0.139 | +1.000 | +0.189 | +1.000 | False |
| raw_25_grasped | obs[25]=0.0 | +0.413 | +0.018 | +1.000 | +0.090 | +0.274 | False |
| raw_25_grasped | obs[25]=1.0 | +0.424 | -0.050 | +1.000 | +0.138 | +0.881 | False |
| raw_26_closed | obs[26]=1.0 | +0.413 | +0.018 | +1.000 | +0.090 | +0.274 | False |
| raw_26_closed | obs[26]=0.0 | +0.449 | -0.023 | +0.947 | +0.544 | -0.909 | True |
| raw_27_time | obs[27]=1.000 | +0.485 | -0.029 | +1.000 | +0.111 | -0.407 | True |
| raw_27_time | obs[27]=0.733 | +0.413 | +0.018 | +1.000 | +0.090 | +0.275 | False |
| raw_27_time | obs[27]=0.500 | +0.408 | +0.007 | +1.000 | +0.103 | +0.539 | False |
| raw_27_time | obs[27]=0.250 | +0.426 | +0.006 | +1.000 | +0.098 | +0.941 | False |
| raw_27_time | obs[27]=0.100 | +0.395 | +0.011 | +1.000 | +0.126 | +1.000 | False |
| raw_27_time | obs[27]=0.020 | +0.356 | +0.011 | +1.000 | +0.137 | +1.000 | False |

## P3: Closed-Loop `day1_planA` (20 seeds at start `(0.303, 0.0, 0.05)`)

| Config | N | Success | Mean Retry | Mean Max Stall (s) | Median / p95 / Worst Stall (s) | Mean Stall Total (s) | Vis % | End Reasons |
|---|---:|---:|---:|---:|---|---:|---:|---|
| day1_planA (db=0.04) | 20 | 9/20 (45.0%) | 0.000 | 1.943 | 1.40 / 4.55 / 4.65 | 10.42 | 9.9% | `{'success': 9, 'timeout_carrying': 8, 'timeout_not_released': 2, 'dropped': 1}` |
| day1_planA (db=0.015) | 20 | 17/20 (85.0%) | 0.150 | 1.667 | 0.60 / 4.37 / 15.10 | 4.79 | 18.1% | `{'success': 17, 'dropped': 2, 'outside_goal': 1}` |
| day1_planA (joint_db) | 20 | 2/20 (10.0%) | 0.000 | 2.090 | 1.82 / 3.58 / 5.00 | 11.46 | 6.9% | `{'timeout_not_released': 3, 'success': 2, 'timeout_carrying': 9, 'dropped': 5, 'outside_goal': 1}` |

## P4: Recovery Prototype Comparison (Off vs On, 20 seeds)

| Scenario | Variant | N | Success | Triggered Seeds | Mean Recoveries | Mean Max Stall (s) | Mean Succ Time (s) | End Reasons |
|---|---|---:|---:|---:|---:|---:|---:|---|
| day1_planA (db=0.04) | Recovery OFF (P3) | 20 | 9/20 (45.0%) | 0/20 | 0.00 | 1.94 | 16.68 | `{'success': 9, 'timeout_carrying': 8, 'timeout_not_released': 2, 'dropped': 1}` |
| day1_planA (db=0.04) | Recovery ON (spec: 0.3s / 1.0s) | 20 | 7/20 (35.0%) | 19/20 | 1.45 | 0.99 | 17.30 | `{'success': 7, 'dropped': 8, 'timeout_carrying': 3, 'grasp_fail': 1, 'outside_goal': 1}` |
| day1_planA (db=0.04) | Recovery ON (tuned: 0.3s / 2.5s + !grasped) | 20 | 8/20 (40.0%) | 3/20 | 0.15 | 1.88 | 15.66 | `{'success': 8, 'timeout_carrying': 7, 'dropped': 3, 'timeout_not_released': 2}` |
| day1_planA (db=0.015) | Recovery OFF (P3) | 20 | 17/20 (85.0%) | 1/20 | 0.15 | 1.67 | 14.04 | `{'success': 17, 'dropped': 2, 'outside_goal': 1}` |
| day1_planA (db=0.015) | Recovery ON (spec: 0.3s / 1.0s) | 20 | 18/20 (90.0%) | 5/20 | 0.30 | 0.62 | 13.43 | `{'success': 18, 'dropped': 1, 'outside_goal': 1}` |
| day1_planA (db=0.015) | Recovery ON (tuned: 0.3s / 2.5s + !grasped) | 20 | 18/20 (90.0%) | 4/20 | 0.25 | 1.02 | 13.96 | `{'success': 18, 'dropped': 2}` |
| P1(b) post-empty-close + PlanA | Recovery OFF (P1 aux) | 20 | 0/20 (0.0%) | 0/20 | 0.00 | 0.00 | - | `{'outside_goal': 10, 'grasp_fail': 8, 'timeout_not_released': 1, 'timeout_carrying': 1}` |
| P1(b) post-empty-close + PlanA | Recovery ON (tuned) | 20 | 9/20 (45.0%) | 19/20 | 1.10 | 0.00 | 22.12 | `{'success': 9, 'outside_goal': 2, 'grasp_fail': 6, 'lift_fail': 2, 'timeout_carrying': 1}` |
| P1(b) push=10 + PlanA | Recovery ON (tuned) | 10 | 8/10 (80.0%) | 10/10 | 1.00 | 0.00 | 21.48 | `{'success': 8, 'outside_goal': 2}` |
| P1(b) push=20 + PlanA | Recovery ON (tuned) | 10 | 1/10 (10.0%) | 9/10 | 1.20 | 0.00 | 27.25 | `{'grasp_fail': 6, 'lift_fail': 2, 'success': 1, 'timeout_carrying': 1}` |
