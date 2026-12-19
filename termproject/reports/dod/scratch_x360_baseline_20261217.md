# x360 재학습 전 시작 기준선 검증 (2026-12-17)

확장 범위 재학습(`docs/44_확장범위_재학습_인수인계_1217.md`)을 시작하기 전 동결본 `A_front_p25_h1/policy_final.zip` 상태를 결정론적으로 기록한다.

## 환경

- 저장소 HEAD `b88f711` (브랜치 `kwakyun/cleanup-stale-docs-plan`). 작업 시점 미추적 파일: `config/exp_A_front_p25_scratch_x360.yaml`, `reports/scratch_x360/`, `runs/A_front_p25_scratch_x360_smoke/`, `tests/test_eval_grid.py`, `tools/{eval_grid,analyze_real_failures_1217}.py`. 다른 작업자가 만든 파일이며 동결 경로는 clean 4/4이다.
- WSL2 Ubuntu, `~/termproject/.venv`: Python 3.12.3, mujoco 3.11.0, stable-baselines3 2.9.2, torch 2.9.1+cpu, numpy 1.26.4.
- 기준선 `baseline_2295861.json`의 env_meta(Python 3.12.3 / mujoco 3.11.0 / SB3 2.9.2 / torch 2.9.1+cpu / numpy 1.26.4 / WSL2)와 버전이 모두 같다.
- 공통 환경변수: `PYTHONPATH=$PWD OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 MUJOCO_GL=egl`. 환경 문제나 코드 수정은 없었다.

## 결과

| 명령 | 종료 코드 | 요약 |
|---|---|---|
| `python3 -m tools.verify_dod --profile fast` | 0 | DOD PASS. 7개 게이트 PASS: G_CONTRACT, G_R1_SYNC, G_CSV_SCHEMA(46열), G_FROZEN(4/4), G_PARITY_FRONT, G_TESTS 23/23, G_HYGIENE(53파일, 위반 0). 소요 시간 4분 3초 |
| `python3 -m tools.check_runner_parity --run A_front_p25_h1` | 0 | `max\|obs_core-obs_env\|=0`, `max\|q_core-q_env\|=0`, PARITY OK |
| `python3 -m tools.check_front_gate --run A_front_p25_h1 --which final` | 0 | ALL GATES PASS. G1 pi col4=83.9084, vf col4=86.1277(<120). G2 행 0: dz=−0.7455, grip=−1. G3 roll ±0.03 범위 max_inf=0.0161(<0.25). G4 q_grip max_inf=0.0302(<0.20) |
| `python3 -m tests.test_arm_io` | 0 | 15/15 |
| `python3 -m tests.test_adapter` | 0 | 전부 PASS |
| `python3 -m tests.test_recovery` | 0 | 전부 PASS |
| `python3 -m tests.test_detector` | 0 | 전부 PASS |
| `python3 -m tests.test_estimator` | 0 | 전부 PASS (E7 day1 replay 포함) |
| `python3 -m tests.test_success_rules` | 0 | 전부 PASS |
| `python3 -m tests.test_runner_front` | 0 | 11/11 |
| `python3 -m tests.test_verify_dod` | 0 | 18/18 (determinism_repeatability 포함) |
| `python3 -m tools.verify_dod --profile candidate --workers 4 --baseline reports/dod/baseline_2295861.json --strict-no-regression` | 0 | DOD PASS. G_TESTS 24/24. G_FAULT_13 81/130(id=9, sag=4, d1=6, 회귀 0, 개선 0). G_TRIAL4: 성공 2/10, first_contact 10/10, first_lift 0/10, ever_lifted 3/10. 소요 시간 452초 |

G_TESTS가 fast에서는 23개, candidate에서는 24개였다. 그 사이에 다른 작업자가 `tests/test_eval_grid.py`를 추가한 것으로 보인다. 두 실행 모두 실패 0이다.

## 기준선 대비 수치 차이

- Fault-13 조건별 성공 수가 기준선과 같다: ideal_planA 10, ideal_planA_parallax 9, occ_real_noise03 10, sag_n015 5, sag_n025 4, sag_n025_parallax 4, sag_n045 0, jetson_off 6, jetson_off_parallax 6, jetson_ti 8, jetson_ti_parallax 9, day1_planA 4, day1_planA_par 6, 합계 81/130.
- 기준선 JSON과 이번 출력(`--json-out`)의 행을 비교했다. 대상은 fault-13의 130행과 trial_4의 10행, 총 140행이다. 비교 필드는 seed, success, end_reason, first_grasp_success, first_contact, first_lift_success, ever_lifted, final_margin_mm, cube_final_dx_mm, sim_time_s, max_stage, drops, recovery_count다. **차이가 있는 행은 0이고 최대 수치 차이는 0.000e+00이다.** verify_dod 비교 결과도 delta_mean_dx_mm=0.0이다.
- 결론: 이 머신(mujoco 3.11.0 / SB3 2.9.2)의 동결 정책 시뮬 평가는 기준선 `358d6d6` 스냅샷을 비트 단위로 재현한다. 이후 시뮬 비교(x360 재학습 후보 vs 동결본)에서 기준선 JSON 수치를 그대로 비교 기준으로 쓸 수 있다. 단, 같은 시드·같은 평가 코드 경로일 때에 한한다.

## 불확실성

- candidate는 `--workers 4`로 실행했다. 워커 수가 결과에 영향을 주지 않는다는 것은 기준선과 일치했다는 점으로만 간접 확인했다.
- 실물 경로(ROS·Jetson)는 이 검증 범위 밖이다.
