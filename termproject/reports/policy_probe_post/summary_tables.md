# Policy Probe Post-Fix Verification (I8: Before A7 vs After I8)

- Seeds: E1=`10×2=20`, E2=`20`
- Active `real.yaml` runner P0/recovery params: `trim_ki=3.0`, `freeze_vision_dist_m=0.045`, `freeze_vision_max_z_m=0.055`, `close_hold_q_rad=0.16`, `floor_anti_windup_z_m=0.012`, `empty_close_detect_s=0.3`, `stall_detect_s=2.5`, `max_retries=3`
- CameraModel `bias_max_m`: `0.0101` (A7 Before had `0.0` bug in `PRESETS['day1_planA']`)

## E1: P1(b) Post-Empty-Close State Injection + PlanA (`gp_z=0.015`, `est=0.3257`)

| Period | Variant | Push (mm) | N | Success | Open | Reclose | Retry Grasp | Triggered | Mean Rec | End Reasons |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Before (A7) | PlanA + Rec OFF | all | 20 | 0/20 (0.0%) | - | 0.80 | 0.50 | 0/20 | 0.00 | `{'outside_goal': 10, 'grasp_fail': 8, 'timeout_not_released': 1, 'timeout_carrying': 1}` |
| Before (A7) | PlanA + Proto Rec ON | all | 20 | 9/20 (45.0%) | - | - | - | 19/20 | 1.10 | `{'success': 9, 'grasp_fail': 6, 'outside_goal': 2, 'lift_fail': 2, 'timeout_carrying': 1}` |
| After (I8) | PlanA Fixed + Rec OFF | all | 20 | 10/20 (50.0%) | 1.00 | 1.00 | 0.50 | 0/20 | 0.00 | `{'success': 10, 'grasp_fail': 10}` |
| After (I8) | PlanA Fixed + Rec OFF | 10 | 10 | 10/10 (100.0%) | 1.00 | 1.00 | 1.00 | 0/10 | 0.00 | `{'success': 10}` |
| After (I8) | PlanA Fixed + Rec OFF | 20 | 10 | 0/10 (0.0%) | 1.00 | 1.00 | 0.00 | 0/10 | 0.00 | `{'grasp_fail': 10}` |
| After (I8) | PlanA Fixed + Rec ON | all | 20 | 10/20 (50.0%) | 1.00 | 1.00 | 0.55 | 7/20 | 0.40 | `{'success': 10, 'grasp_fail': 10}` |
| After (I8) | PlanA Fixed + Rec ON | 10 | 10 | 10/10 (100.0%) | 1.00 | 1.00 | 1.00 | 0/10 | 0.00 | `{'success': 10}` |
| After (I8) | PlanA Fixed + Rec ON | 20 | 10 | 0/10 (0.0%) | 1.00 | 1.00 | 0.10 | 7/10 | 0.80 | `{'grasp_fail': 10}` |

## E2: Closed-Loop `day1_planA` at `(0.303, 0.0, 0.05)` (Before A7 vs After I8)

| Deadband | Period / Variant | N | Success | First Grasp | Mean Retry | Mean Rec | Dropped End | Mean Max Stall (s) | Mean Push (mm) | End Reasons |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| db=0.04 | Before (A7) PlanA OFF | 20 | 9/20 (45.0%) | - | 0.000 | 0.00 | 1 | 1.94 | - | `{'success': 9, 'timeout_carrying': 8, 'timeout_not_released': 2, 'dropped': 1}` |
| db=0.04 | Before (A7) Proto ON (spec 1.0s) | 20 | 7/20 (35.0%) | - | - | 1.45 | 8 | 0.99 | - | `{'success': 7, 'dropped': 8, 'timeout_carrying': 3, 'grasp_fail': 1, 'outside_goal': 1}` |
| db=0.04 | Before (A7) Proto ON (tuned 2.5s) | 20 | 8/20 (40.0%) | - | - | 0.15 | 3 | 1.88 | - | `{'success': 8, 'timeout_carrying': 7, 'dropped': 3, 'timeout_not_released': 2}` |
| db=0.04 | After (I8) PlanA Fixed + Rec OFF | 20 | 0/20 (0.0%) | 20/20 (100%) | 0.300 | 0.00 | 9 | 4.89 | 14.79 | `{'dropped': 9, 'grasp_fail': 5, 'lift_fail': 2, 'timeout_carrying': 4}` |
| db=0.04 | After (I8) PlanA Fixed + Rec ON | 20 | 0/20 (0.0%) | 20/20 (100%) | 0.250 | 1.10 | 12 | 4.17 | 14.79 | `{'dropped': 12, 'grasp_fail': 4, 'outside_goal': 1, 'timeout_carrying': 3}` |
| db=0.015 | Before (A7) PlanA OFF | 20 | 17/20 (85.0%) | - | 0.150 | 0.00 | 2 | 1.67 | - | `{'success': 17, 'dropped': 2, 'outside_goal': 1}` |
| db=0.015 | Before (A7) Proto ON (tuned 2.5s) | 20 | 18/20 (90.0%) | - | - | 0.25 | 2 | 1.02 | - | `{'success': 18, 'dropped': 2}` |
| db=0.015 | After (I8) PlanA Fixed + Rec OFF | 20 | 9/20 (45.0%) | 20/20 (100%) | 0.000 | 0.00 | 0 | 1.12 | 12.06 | `{'success': 9, 'outside_goal': 10, 'timeout_carrying': 1}` |
| db=0.015 | After (I8) PlanA Fixed + Rec ON | 20 | 9/20 (45.0%) | 20/20 (100%) | 0.000 | 0.00 | 0 | 1.12 | 12.06 | `{'success': 9, 'outside_goal': 10, 'timeout_carrying': 1}` |
| joint_db | Before (A7) PlanA OFF | 20 | 2/20 (10.0%) | - | 0.000 | 0.00 | 5 | 2.09 | - | `{'timeout_carrying': 9, 'dropped': 5, 'timeout_not_released': 3, 'success': 2, 'outside_goal': 1}` |
| joint_db | After (I8) PlanA Fixed + Rec OFF | 20 | 15/20 (75.0%) | 20/20 (100%) | 0.000 | 0.00 | 1 | 1.61 | 12.89 | `{'timeout_carrying': 4, 'success': 15, 'dropped': 1}` |
| joint_db | After (I8) PlanA Fixed + Rec ON | 20 | 15/20 (75.0%) | 20/20 (100%) | 0.000 | 0.10 | 1 | 1.31 | 12.89 | `{'timeout_carrying': 4, 'success': 15, 'dropped': 1}` |

## Delta Summary (Recovery OFF->ON & Before A7->After I8)

| Comparison | Before / OFF | After / ON | Delta (%p) |
|---|---|---|---:|
| E1 P1(b)+PlanA: I8 OFF vs I8 ON | 10/20 (50.0%) | 10/20 (50.0%) | +0.0%p |
| E1 P1(b)+PlanA: A7 OFF -> I8 OFF (P0 fix effect) | 0/20 (0.0%) | 10/20 (50.0%) | +50.0%p |
| E1 P1(b)+PlanA: A7 Proto ON -> I8 RecWrapper ON | 9/20 (45.0%) | 10/20 (50.0%) | +5.0%p |
| E2 db=0.04: I8 OFF vs I8 ON | 0/20 (0.0%) | 0/20 (0.0%) | +0.0%p |
| E2 db=0.04: A7 PlanA OFF -> I8 PlanA Fixed OFF | 9/20 (45.0%) | 0/20 (0.0%) | -45.0%p |
| E2 db=0.04: A7 Proto ON (tuned) -> I8 RecWrapper ON | 8/20 (40.0%) | 0/20 (0.0%) | -40.0%p |
| E2 db=0.015: I8 OFF vs I8 ON | 9/20 (45.0%) | 9/20 (45.0%) | +0.0%p |
| E2 db=0.015: A7 PlanA OFF -> I8 PlanA Fixed ON | 17/20 (85.0%) | 9/20 (45.0%) | -40.0%p |
| E2 joint_db: I8 OFF vs I8 ON | 15/20 (75.0%) | 15/20 (75.0%) | +0.0%p |
| E2 joint_db: A7 PlanA OFF -> I8 PlanA Fixed ON | 2/20 (10.0%) | 15/20 (75.0%) | +65.0%p |

## E3: Recovery Trigger Ablation & `release_hold_guard` Check (Recovery ON)

| Group | Episodes | Triggered | Total Triggers | `empty_close` | `arm_stall` | `stage=4` False Triggers | Guard Active Steps | Guard Blocked Stall Steps (Ep) | Stage Distribution |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| E1_push10 | 10 | 0 | 0 | 0 | 0 | 0 | 360 | 0 (0) | `{}` |
| E1_push20 | 10 | 7 | 8 | 0 | 8 | 0 | 530 | 5 (3) | `{'0': 8}` |
| db_0p015 | 20 | 0 | 0 | 0 | 0 | 0 | 665 | 155 (19) | `{}` |
| db_0p04 | 20 | 17 | 22 | 16 | 6 | 0 | 462 | 260 (14) | `{'0': 18, '1': 3, '3': 1}` |
| joint_db | 20 | 2 | 2 | 2 | 0 | 0 | 658 | 240 (18) | `{'0': 1, '1': 1}` |
| **E2 Total** | **60** | **19** | **24** | **18** | **6** | **0** | **1785** | **655 (51)** | - |
