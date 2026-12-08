# W1 — 운반 중 떨림 제거 (docs/24 Phase 5) 평가 요약

기준(비교 대상) = `A_sym_horiz_p90 final` (per_joint 제어기). 신규 = `A_sym_horiz_p90_uni` (`control.joint_rate_limit: uniform`,
같은 레시피: PPO, steps 200,000 → 실제 202,752, n_envs 6, seed 7, 학습 1351 s). 모든 수치는 이 작업 중 직접 실행한 값이다.

## 1. 고정 행동 시험 (정책 없음, `tools.jitter_plant_test`) — Phase 5-1
| seed | 제어기 | 높이 진폭 zosc | shoulder_lift 증분 |
|---|---|---|---|
| 3 | per_joint | 0.452 mm | 0.007/0.0158 교대 |
| 3 | **uniform** | **0.022 mm** | 0.0098 일정 |
| 8 | per_joint | 0.528 mm | 0.015/0.001 교대 |
| 8 | **uniform** | **0.036 mm** | 0.0094 일정 |

## 2. 명목 평가 (`pickplace.evaluate`, 공식 10 + 추가 100)
| 정책 | 공식 | 추가 | 합계 | 종료 사유(실패) |
|---|---|---|---|---|
| A_sym_horiz_p90 final (docs/23) | 9/10 | 93/100 | 102/110 (92.7%) | timeout_carrying 포함 |
| **uni best** | 9/10 | 99/100 | **108/110 (98.2%)** | outside_goal 1 (공식 seed 6), dropped 1 |
| **uni final** | 9/10 | 95/100 | **104/110 (94.5%)** | dropped 5, out_of_area 1 |

두 체크포인트 모두 `timeout_carrying` 0.

## 3. 운반 구간 떨림 지표 (env.step, seed 0~9 평균, `jitter_metrics.py`)
| 정책 | 성공 | 운반 s | zosc (관문) | adz_rev/s (관문) | a10 (10 Hz 성분) | adz_rev_db/s | zosc_flat | 높이 속도 스펙트럼 최대 |
|---|---|---|---|---|---|---|---|---|
| p90 final | 9/10 | 5.49 | 0.824 | 8.87 | 0.463 mm | 5.49 | 0.248 | 3.9 Hz |
| uni best | 9/10 | 3.13 | 0.729 | 5.42 | 0.198 mm | 1.52 | 0.150 | 1.4 Hz |
| uni final | 9/10 | 3.11 | 0.698 | 4.45 | 0.183 mm | 0.97 | 0.137 | 1.3 Hz |

- 관문 지표 정의(`tools.jitter_counterfactual`): zosc = std(diff gp_z)/2 → stage 2 의 **놓기 하강까지 포함**해 정상 운동 속도 변화를 진폭으로 센다.
  adz_rev = a_dz 차분 부호 반전 → 거의 평평한 a_dz 의 미세 변화도 센다. seed 3 그림처럼 톱니가 사라진 궤적도 zosc 0.46~0.54 mm로 나온다.
- 보조 지표: a10 = 2스텝 주기 성분 진폭 (hp = z_k − (z_{k−1}+z_{k+1})/2, A = std(hp)/2), adz_rev_db = |Δa_dz|>0.02 변화만 센 반전, zosc_flat = 높이 유지 구간(|v|<2 mm/스텝)만.
- `before_after_seed3.png`: seed 3 운반 a_dz·gp_z(톱니 소멸, 운반 6.10 → 4.85/4.70 s), 고정 행동 shoulder_lift 증분.

## 4. sim_faults (`eval_faults.py`, docs/23 와 같은 스위트, real.yaml 러너 + RecoveryWrapper, workers ≤ 3)
| 정책 | ideal | ideal_boundary | occ_real | joint_db_day2 |
|---|---|---|---|---|
| p90 final (재측정, docs/23 와 동일) | 9/10 | 26/27 | 8/10 | 7/10 |
| uni best | 2/10 (outside_goal 8) | 12/27 | 4/10 | 2/10 |
| uni final | 5/10 | 14/27 | 5/10 | 1/10 |
| p90 final + uniform 강제 (재학습 없음) | 7/10 | 15/27 | 6/10 | 3/10 |

### 원인 진단 (`diag_runner_stack.py` → `diag_runner_stack.txt`)
- 보정을 전부 끈 러너 경로(RAW)에서는 **두 정책 모두** ideal 4~6/10 이다 (env.step 경로는 9/10). `step_q` 물리는 env.step 과 비트 일치(check_parity 0.0)하므로, 차이는 러너 어댑터 경로(측정/목표 변환·평활·trim 등)에서 생긴다.
- real.yaml 의 보정 묶음은 p90 per_joint 정책을 4/10 → 9/10 으로 올리지만, 같은 묶음이 uni 정책은 6/10 → 2/10 으로 떨어뜨린다. 제어기만 uniform 으로 바꾼 p90 정책도 9 → 7/10 (joint_db_day2 7 → 3/10)로 떨어진다.
  → real.yaml 보정 스택은 **A_sym_horiz_p90 per_joint 동역학에 맞춰 조율된 상태**이며, 제어기가 바뀌면 이 조율이 무너진다. 하나의 키가 원인이 아니다(단일 키 소거는 2~6/10).
- 10회 스위트는 분산이 크다(단일 키 변경에 2↔6/10 진동).
