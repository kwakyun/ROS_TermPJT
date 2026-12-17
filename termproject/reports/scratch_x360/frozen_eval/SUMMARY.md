# eval_gate_x360 — A_front_p25_h1 final (동결, 복사본)

- 정책: `reports/scratch_x360/frozen_eval/policy_final.zip` (sha256 `c7ba1be31041a08c…`)
- 설정: exp ['config/exp_A_front_v1.yaml', 'config/exp_A_front_v1_r1.yaml', 'config/exp_A_front_p25.yaml', 'config/exp_A_front_p25_stage1.yaml']
- 확장 환경 오버레이: `config/exp_A_front_p25_scratch_x360.yaml` → spawn x [0.27, 0.36]
- 고정 관측 편향: [0.008, 0.0] m (카메라 측정만, 물리·판정은 참값)
- 시드: 규정 [0, 1, 2, 3, 4, 5, 6, 7, 8, 9], 무작위 1000..1059, 확장 1000..1099, 격자 base [0, 1000, 2000] × per_pose(+i)
- 실행: 1243 s (이번 실행분), 프로세스 2, 재사용 부분결과 0/87 job, mujoco 3.11.0

- run_config 동등성(`runs/A_front_p25_h1/run_config.yaml` vs 로드 결과, `_effective` 제외): 일치

## 무작위 (격자와 합산하지 않음)

| 섹션 | 환경 | 성공 | 들기 | 해제 | 2초 유지 | 낙하 | 빈 닫힘 | 잡고 미개방 | 안착 여유 mm 평균/최소 | 성공 시간 s | end_reason |
|---|---|---|---|---|---|---|---|---|---|---|---|
| official | 규정 x[0.27,0.33] 시드 0~9 | 9/10 | 10 | 9 | 9 | 1 | 0 | 0 | 9.32 / 3.89 | 14.02 | {'success': 9, 'dropped': 1} |
| regulation_random | 규정 x[0.27,0.33] 무작위 60 | 47/60 | 57 | 47 | 47 | 10 | 3 | 3 | 8.81 / 3.52 | 13.89 | {'success': 47, 'dropped': 7, 'grasp_fail': 3, 'out_of_area': 3} |
| wide | 확장 x[0.27, 0.36] 무작위 100 정상 | 60/100 | 75 | 62 | 60 | 13 | 14 | 4 | 8.97 / 3.53 | 14.14 | {'grasp_fail': 23, 'success': 60, 'outside_goal': 2, 'dropped': 9, 'out_of_area': 5, 'timeout_carrying': 1} |
| wide_bias | 확장 무작위 100 +편향 [0.008, 0.0] | 45/100 | 71 | 58 | 45 | 12 | 10 | 6 | 2.72 / 0.73 | 13.92 | {'timeout_carrying': 1, 'success': 45, 'outside_goal': 13, 'dropped': 12, 'grasp_fail': 28, 'lift_fail': 1} |

### 확장 무작위 시작 X 구간별 (정상 / +편향)

| X 구간 | 정상 | +편향 |
|---|---|---|
| [0.27,0.30) | 27/34 | 22/34 |
| [0.30,0.33) | 28/39 | 22/39 |
| [0.33,0.36] | 5/27 | 1/27 |

### 확장 무작위 X × |y| × yaw 구간 (정상 / +편향)

| 구간 | 정상 | +편향 |
|---|---|---|
| [0.27,0.30)|center|axis | 9/9 | 9/9 |
| [0.27,0.30)|center|diag | 7/9 | 4/9 |
| [0.27,0.30)|side|axis | 3/4 | 3/4 |
| [0.27,0.30)|side|diag | 8/12 | 6/12 |
| [0.30,0.33)|center|axis | 8/8 | 7/8 |
| [0.30,0.33)|center|diag | 8/13 | 6/13 |
| [0.30,0.33)|side|axis | 8/9 | 5/9 |
| [0.30,0.33)|side|diag | 4/9 | 4/9 |
| [0.33,0.36]|center|axis | 2/5 | 0/5 |
| [0.33,0.36]|center|diag | 2/10 | 1/10 |
| [0.33,0.36]|side|axis | 0/3 | 0/3 |
| [0.33,0.36]|side|diag | 1/9 | 0/9 |

## 격자 12포즈 — 정상 (seed별 / 합계)

| x | seed 0 | seed 1000 | seed 2000 | 합계 | 들기 | 해제 | 낙하 | 빈 닫힘 | 잡고 미개방 | end_reason |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.270 | 7/12 | 8/12 | 8/12 | **23/36** | 28 | 23 | 4 | 8 | 4 | {'timeout_not_released': 1, 'success': 23, 'grasp_fail': 8, 'dropped': 3, 'out_of_area': 1} |
| 0.285 | 10/12 | 10/12 | 11/12 | **31/36** | 35 | 32 | 3 | 1 | 0 | {'success': 31, 'outside_goal': 1, 'dropped': 3, 'out_of_area': 1} |
| 0.300 | 8/12 | 7/12 | 7/12 | **22/36** | 33 | 22 | 10 | 3 | 5 | {'success': 22, 'out_of_area': 4, 'dropped': 7, 'grasp_fail': 3} |
| 0.320 | 7/12 | 6/12 | 7/12 | **20/36** | 29 | 20 | 9 | 7 | 7 | {'success': 20, 'dropped': 8, 'grasp_fail': 6, 'out_of_area': 2} |
| 0.330 | 5/12 | 4/12 | 5/12 | **14/36** | 23 | 14 | 8 | 12 | 6 | {'grasp_fail': 10, 'success': 14, 'out_of_area': 3, 'dropped': 8, 'timeout_not_released': 1} |
| 0.338 | 0/12 | 0/12 | 1/12 | **1/36** | 5 | 1 | 2 | 18 | 4 | {'grasp_fail': 27, 'timeout_carrying': 2, 'out_of_area': 5, 'success': 1, 'dropped': 1} |
| 0.345 | 1/12 | 0/12 | 0/12 | **1/36** | 10 | 1 | 7 | 13 | 9 | {'grasp_fail': 22, 'dropped': 3, 'lift_fail': 2, 'success': 1, 'out_of_area': 4, 'timeout_carrying': 4} |
| 0.360 | 1/12 | 0/12 | 0/12 | **1/36** | 10 | 1 | 7 | 12 | 8 | {'grasp_fail': 23, 'lift_fail': 3, 'timeout_carrying': 2, 'success': 1, 'dropped': 5, 'out_of_area': 2} |

## 격자 12포즈 — +편향 [0.008, 0.0] (seed별 / 합계)

| x | seed 0 | seed 1000 | seed 2000 | 합계 | 들기 | 해제 | 낙하 | 빈 닫힘 | 잡고 미개방 | end_reason |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.270 | 7/12 | 8/12 | 8/12 | **23/36** | 36 | 26 | 9 | 0 | 5 | {'dropped': 9, 'success': 23, 'outside_goal': 3, 'timeout_carrying': 1} |
| 0.285 | 8/12 | 8/12 | 8/12 | **24/36** | 36 | 27 | 9 | 0 | 2 | {'success': 24, 'outside_goal': 3, 'dropped': 9} |
| 0.300 | 7/12 | 8/12 | 7/12 | **22/36** | 35 | 28 | 5 | 1 | 3 | {'success': 22, 'outside_goal': 6, 'dropped': 5, 'timeout_not_released': 1, 'grasp_fail': 1, 'timeout_carrying': 1} |
| 0.320 | 5/12 | 6/12 | 5/12 | **16/36** | 28 | 16 | 9 | 8 | 10 | {'grasp_fail': 5, 'dropped': 6, 'success': 16, 'out_of_area': 6, 'timeout_carrying': 1, 'timeout_not_released': 2} |
| 0.330 | 1/12 | 0/12 | 3/12 | **4/36** | 11 | 4 | 3 | 12 | 7 | {'grasp_fail': 24, 'timeout_carrying': 3, 'success': 4, 'dropped': 2, 'lift_fail': 1, 'out_of_area': 1, 'timeout_not_released': 1} |
| 0.338 | 0/12 | 0/12 | 1/12 | **1/36** | 16 | 1 | 9 | 8 | 15 | {'grasp_fail': 17, 'dropped': 8, 'out_of_area': 1, 'timeout_carrying': 4, 'lift_fail': 3, 'timeout_not_released': 2, 'success': 1} |
| 0.345 | 0/12 | 0/12 | 0/12 | **0/36** | 17 | 1 | 7 | 7 | 16 | {'timeout_carrying': 8, 'grasp_fail': 19, 'dropped': 5, 'lift_fail': 1, 'out_of_area': 1, 'timeout_not_released': 1, 'outside_goal': 1} |
| 0.360 | 0/12 | 0/12 | 1/12 | **1/36** | 7 | 1 | 3 | 12 | 6 | {'grasp_fail': 26, 'timeout_carrying': 3, 'lift_fail': 1, 'out_of_area': 3, 'dropped': 2, 'success': 1} |

## seed 0 시드 방식 진단 (docs/44 기준선 판단용)

| x | fixed | per_pose | stream |
|---|---|---|---|
| 0.338 | 0/12 | 0/12 | 1/12 |
| 0.345 | 0/12 | 1/12 | 0/12 |
| 0.360 | 2/12 | 1/12 | 0/12 |
| 0.368 | 0/12 | 0/12 | 0/12 |

## 실행 기록·해석 (2026-12-17~18, 수기 추가)

- 실행 명령(WSL, termproject/): `python3 -m tools.eval_gate_x360 --policy reports/scratch_x360/frozen_eval/policy_final.zip --exp config/exp_A_front_v1.yaml config/exp_A_front_v1_r1.yaml config/exp_A_front_p25.yaml config/exp_A_front_p25_stage1.yaml --check-run-config runs/A_front_p25_h1/run_config.yaml --out reports/scratch_x360/frozen_eval --label "A_front_p25_h1 final (동결, 복사본)" --seedmode-x 0.338 0.345 0.360 0.368 --jobs 2` → rc=0, real 20m45s, 87 job/990회 (로그 `run.log`).
- 이전 시도: ① `/usr/bin/time -v` 래퍼가 venv 밖 python3 를 잡아 즉시 실패(`run_failed_usrbin_time.log`, gymnasium 없음) ② 6프로세스 실행이 23:3x WSL 재시작으로 저장 전 종료(부분결과 없음). 위 최종 결과는 전 항목을 새로 돌린 것(재사용 0/87).
- 복사본: `policy_final.zip` sha256 c7ba1be3…38a0 = 동결 원본. exp 체인 로드 결과와 동결 `run_config.yaml` diff 0건(`_effective` 제외).
- 교차 검증: `python3 -m pickplace.evaluate --policy <복사본> --exp <같은 체인> --extra 60 --tag crosscheck_regulation` (rc=0) → official 9/10, extra 47/60. 이 도구의 규정 70회와 시드별 성공·end_reason·시작 x 가 70/70 일치.
- 과거 참고값 39/60 의 출처 조건은 찾지 못했다. 동결 run 의 기존 `eval_nominal_final`(10/10, 91/100)은 같은 시드에서 시작 위치가 현재 코드와 다르다(시드 1000: x 0.301 → 현재 0.315) — 이후 spawn 샘플링이 바뀐 것으로 보이며 현재 비교 기준은 이 파일의 값이다.
- docs/44 의 "seed 0 기준선(0.338 0/12, 0.345 0/12, 0.360 2/12, 0.368 0/12)"은 **fixed(모든 포즈 seed 0)** 결과와 네 x 모두 일치한다. per_pose(0/1/1/0)·stream(1/0/0/0)은 불일치. 즉 해당 기준선은 관절 관측 편향 1회 추출에 묶인 값이다.
- base seed 반복 변동(per_pose, 정상): 같은 x 에서 seed 간 최대 차이 1회(0.270 7/8/8, 0.300 8/7/7, 0.330 5/4/5 등). +편향 0.330 은 1/0/3 으로 2회.
- 빈 닫힘(empty_close)은 "닫기 명령 후 미들기"만 센다. grasp_fail 중 닫기 명령 자체가 없던 회차는 빈 닫힘에 포함되지 않는다(예: 정상 0.338 grasp_fail 27, 빈 닫힘 18).
