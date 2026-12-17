# W10 — 미개방 대책 A: 쥔 동안 손 안 큐브 추정 높이 일관화 (기본 꺼짐, 12/18)

- 근거 분석: `no_release_diag.md` §4·§6 대안 A. 12/17 실물에서 쥔 큐브 판독 − FK 그립점 x가 운반 높이(z ≥ 25 mm)에서 판 근처보다 −X 9~13 mm 치우쳤다.
- 동결 정책(`A_front_p25_h1/policy_final.zip`)과 `CubeEstimator` 공용 계약은 바꾸지 않았다. 러너 어댑터 안에서만 적용한다.
- **이 옵션은 실물 검증 전이다. `inhand_height_mode: none`(기존 동작과 비트 동일)으로 커밋하고, 켤지는 실습에서 결정한다.**

## 1. 설계 선택

| 구조 | 동작 | 장점 | 단점 |
|---|---|---|---|
| `hold` (FK 오프셋 고정) | 쥔 상태에서 그립점 z > `min_z`(15 mm)이면 판독을 추정기에 넘기지 않는다. 그러면 `CubeEstimator`의 기존 '손 안 오프셋 유지' 경로가 판 근처에서 잰 오프셋 + FK로 위치를 낸다. | 새 추정 경로가 없다. 기존 가림 운반 경로(`grasp_jaw_contact_offset_m`)를 그대로 쓴다. 편향 크기를 몰라도 된다. | **손 안 미끄럼·회전을 따라가지 못한다.** 시뮬 yaw 45° 파지에서 운반 중 큐브가 56°→92°로 돌며 x가 −8 mm 밀렸고, 추정이 9 mm 틀린 채 놓아 5/5 목표 밖이 됐다(§3). |
| `comp` (높이별 보정 d(z)) | 쥔 상태 판독(carry_parallax 재투영 뒤)에 `w(z)·comp_xy`를 더한다. w는 z가 `min_z` 15 mm → `full_z` 25 mm일 때 0 → 1로 선형이다. 기본 `comp_xy`는 [+0.010, 0]이다. | 카메라를 계속 쓰므로 미끄럼을 따라간다. 판 근처(z ≤ 15 mm) 판독은 손대지 않는다. | 편향 크기(실측 9~13 mm)를 상수로 넣는다. **편향이 없거나 크기가 다르면 그만큼 오차를 새로 만든다**(§3 고정 편향 +8 조건에서 13/30). |

- 처음에는 `hold`가 더 단순하고 근거가 강하다고 보고 구현했다. 폐루프 시뮬에서 미끄럼 회귀가 나와 `comp`를 같은 키 묶음의 두 번째 모드로 추가했다.
- 두 모드는 하나의 키 `inhand_height_mode: none | hold | comp`로 고른다. 동시 적용은 불가능하다.
- 단일 소유자:
  - 손 안 높이 보정은 이 블록 하나에서만 한다. `CubeEstimator`, `carry_parallax`, `grasp_jaw_contact_offset`은 바꾸지 않았다.
  - `hold`일 때 z > 15 mm에서는 parallax에 넘길 입력이 없다. 따라서 이중 보정이 없다.
  - `comp`는 parallax 재투영 뒤에 더한다. W7 d_corr가 parallax를 적용한 값이기 때문이다.
- 놓기 래치 이후, 빈 손(닫힘 명령 없음 또는 q_grip ≤ grasp_detect), z ≤ `min_z`에서는 두 모드 모두 아무것도 하지 않는다.

## 2. 구현과 설정

- `real/policy_runner.py`:
  - 상수 `INHAND_HEIGHT_MODES`를 추가했다. `RealRunnerAdapter.__init__`이 키를 읽고 검증한다. 잘못된 모드나 `full_z ≤ min_z`(comp)이면 `ValueError`를 낸다.
  - `step()`에서 parallax 직전에 `hold`, 직후에 `comp`를 적용한다.
  - meta에 `inhand_height`(적용 여부)를 추가했다. CSV 46열 스키마는 바꾸지 않았다.
- `real/config/real.yaml` `runner.by_approach.front_tilt`에 키 4개만 추가했다: `inhand_height_mode: none`, `inhand_height_min_z_m: 0.015`, `inhand_height_full_z_m: 0.025`, `inhand_height_comp_xy_m: [0.010, 0.0]`. 다른 값은 바꾸지 않았다.
- `real/config/r1/r1{a,b,c}.yaml`: `python3 -m tools.make_r1_configs`로 다시 만들었다. diff는 각 파일에 위 4줄 추가뿐이다.
- `tools/sim_faults.py` `CameraModel`에 높이 의존 손 안 판독 편향 결함을 추가했다(기본 0 = 비활성).
  - 키: `inhand_height_bias_xy_m`, `inhand_height_bias_z_m`(기본 15→25 mm), `inhand_lift_min_m`(3 mm).
  - 큐브가 판에서 들린 동안에만 그립점 z 램프 가중으로 더한다. W7 `sim_height_bias.py`와 같은 모양이지만 RealRunnerAdapter 경로(`run_episode`)에서 쓸 수 있다.
- `tests/test_inhand_hold.py`(H1~H6):
  - none은 키 없음과 비트 동일하다. hold·comp도 빈 손 시퀀스에서는 none과 비트 동일하다.
  - hold: 높은 z에서 −X 10 mm 판독을 무시하고 FK + 오프셋을 따른다. parallax를 켜도 직전 오프셋을 유지한다. 낮은 z로 오면 카메라를 다시 쓴다.
  - hold·comp 모두 놓은 뒤에는 판독을 그대로 쓴다.
  - real.yaml 기본값은 none이다. comp는 편향을 상쇄하고, 잘못된 설정은 거부한다.

### 켜는 법 / 되돌리는 법 (실습 당일)
1. `real/config/real.yaml` → `runner.by_approach.front_tilt.inhand_height_mode: comp`(권장 후보, §4) 또는 `hold`로 바꾼다.
2. `python3 -m tools.make_r1_configs`를 실행한다. 이걸 빼면 `verify_dod` G_R1_SYNC가 실패한다.
3. 검사 도우미(`tools/eval_day.py`)와 러너를 **새로 기동**한다. `--resume`으로 이어 붙이지 않는다. 설정은 러너 시작 때 한 번만 읽기 때문이다.
4. 되돌리기: 값을 `none`으로 바꾼 뒤 2~3을 반복한다. none은 코드 경로상 기존과 비트 동일하다(H1, parity).

## 3. 검증 (Before = none, After = hold / comp)

### 결정론 게이트
- `python3 -m tests.test_inhand_hold`: 6/6 PASS.
- 관련 기존 테스트는 모두 rc=0이다: `test_adapter`, `test_runner_front` 11/11, `test_recovery`, `test_estimator` 8/8, `test_arm_io` 15/15, `test_detector`, `test_success_rules`, `test_verify_dod` 18/18. 실행은 `inhand_tests.sh`로 했다.
- `python3 -m tools.check_runner_parity --run A_front_p25_h1`: `max |obs_core - obs_env| = 0`, `max |q_core - q_env| = 0`, PARITY OK.
- `python3 -m tools.verify_dod --profile fast`: **DOD PASS**. G_CONTRACT·G_R1_SYNC·G_CSV_SCHEMA(46열)·G_FROZEN 4/4·G_PARITY_FRONT·G_TESTS 27/27·G_HYGIENE가 모두 PASS다.

### 폐루프 시뮬 (`inhand_sim.py`)
- 경로: `sim_faults.run_episode` = PolicyCore + RealRunnerAdapter. 러너 설정은 front_tilt 블록이고 복구는 켰다.
- 포즈: W4 미개방 6포즈 × 시드 0~4 = 30회.
- 결함 `hb-10`: 들린 큐브 판독 x에 z 15→25 mm 램프로 −10 mm를 더한다. 시뮬은 참 3D 좌표라 parallax 보정은 꺼진다(`build_adapter_cfg` 기본).

| 회차별 고정 판독 편향 | 높이 편향 | none | hold | comp |
|---|---|--:|--:|--:|
| 0 (`inhand_sim_zb/`) | 없음 | 29/30 | 28/30 (쥔 채 미개방 1) | 29/30 (미개방 1) |
| 0 | **−10 mm** | 26/30 (**쥔 채 미개방 4**, 모두 #16) | 28/30 (미개방 1) | **30/30** |
| +8 mm, #4는 0 (`inhand_sim/`, W7 실물 편향 조건) | 없음 | **30/30** | 25/30 (#16 0/5) | **13/30** (#5 1/5, #16 0/5, #36 0/5, #40 2/5) |
| +8 mm | −10 mm | 29/30 (#20 쥔 채 미개방 1) | 25/30 (#16 0/5) | 30/30 |

- **새 사실**: 러너 경로 시뮬에서는 높이 편향만으로 실물 증상('쥔 채 목표 근처에서 미개방, 판 근처 추정 x 0.40~0.42')이 재현된다(4/30·1/30). W7 GridEnv(env 경로)에서는 0/30이었다. comp는 두 조건 모두 30/30으로 이를 없앴다.
- `hold`의 실패는 전부 yaw 45° 포즈(#16)다. 파지 뒤 운반 중 손 안 회전(56°→92°)과 x −8 mm 밀림을 따라가지 못하고, 놓을 때 판독으로 돌아오며 목표 밖(−1~−2.4 mm)에 놓았다. 진단 trace는 같은 시드의 none과 비교했다.
- `comp`의 고정 편향 +8 / 높이 편향 없음 조건에서 13/30이 나온 이유:
  - +8 mm 편향 때문에 이미 목표 −X 가장자리에 놓이는 조건이다.
  - 여기에 없는 편향을 +10 mm로 '보정'하면서 운반 중 그립점이 −X로 더 갔다.
  - 판 근처에서 추정 0.3855에 열어 0.06~2.3 mm 차로 목표 밖이 됐다.
  - **편향 크기가 실제와 다르면 comp는 크게 해롭다**는 직접 증거다.

### 오프라인 충실 재생 (`inhand_replay.py`, 개방 루프·팔 궤적은 로그 그대로, `inhand_replay.json`)
- none 재생 a_grip 충실도: p95 ≤ 0.0034. W7과 같다.

| 12/17 회차 | 운반 중 추정−그립점 x 중앙 [mm] none → hold / comp | 운반 중 a_dx 평균 none → hold / comp | 판 근처 추정 x 중앙 none / hold / comp | 개방 틱 |
|---|---|---|---|---|
| ✋ #4 | −1.2 → +9.5 / +8.3 | 0.075 → 0.031 / 0.045 | 0.4035 / 0.4048 / 0.4045 | 0 / 0 / 0 |
| ✋ #5 | −4.3 → +2.7 / +4.3 | 0.060 → 0.032 / 0.022 | 0.4045 / 0.4047 / 0.4052 | 0 / 0 / 0 |
| ✋ #16 | −8.0 → −1.7 / +1.4 | 0.058 → 0.005 / −0.009 | 0.3993 / 0.3994 / 0.3994 | 0 / 0 / 0 |
| ✋ #20 | +1.9 → +11.0 / +10.7 | 0.057 → 0.000 / 0.009 | 0.4088 (셋 다) | 0 / 0 / 0 |
| ✋ #36 | +6.6 → +11.8 / +14.2 | 0.083 → 0.065 / 0.059 | 0.4108 / 0.4142 / 0.4132 | 0 / 0 / 0 |
| ✋ #40 | +3.7 → +14.9 / +11.7 | 0.060 → 0.018 / 0.030 | 0.4028 / 0.4061 / 0.4040 | 0 / 0 / 0 |
| ✔ #6·#7·#15·#35 | — | 감소 | — | 셋 다 열림. 개방 시 추정 x 0.396~0.401 |
| ✔ #21 (z 22 mm 공중 개방) | +11.1 → +15.5 / +19.3 | — | — | none·hold 열림, **comp 안 열림** |
| ✔ #41 (z 27 mm 공중 개방) | +4.1 → +11.0 / +18.2 | — | — | none 열림, **hold·comp 안 열림** |

- 운반 중 정책의 +X 명령(a_dx)이 두 모드 모두 줄었다. '그립점 +X 과주행' 계기가 약해지는 방향이다.
- 개방 루프라 판 근처 위치는 로그 그대로다. 그래서 미개방 6회의 개방 틱은 0으로 남는다. 폐루프 효과는 위 시뮬로만 볼 수 있다.
- **위험 신호**: 실물 성공 회차 중 공중(z 22~27 mm)에서 연 2회(#21·#41)는 그 높이의 −X 편향 덕에 '목표 안'으로 보여 열렸던 것이다. 보정하면 그 틱에서 열리지 않는다(개방 루프 기준). 폐루프에서는 경로가 바뀌므로 결과를 단정할 수 없다.

## 4. 결론·권고와 위험

- **기본값은 none으로 커밋한다**(DoD fast PASS, parity 0, 기존 동작 비트 동일).
- **`hold`는 권장하지 않는다.** 손 안 미끄럼이 있는 yaw 45° 파지에서 시뮬 0/5가 나왔다. 실물 미개방 #16도 yaw 45°다.
- 실습에서 시도한다면 **`comp` + `comp_xy` [0.010, 0]이 후보**다. 근거는 다음과 같다.
  - 실물 편향은 미개방 6회와 성공 14회 모두에서 일관됐다(W7 §4, 9~13 mm).
  - 러너 경로 시뮬에서 높이 편향이 실물 증상을 재현했고, comp가 30/30으로 이를 없앴다.
- comp의 위험:
  - 편향이 없거나 작아지면(카메라 재장착·재보정 뒤) 해롭다. 시뮬에서 최대 13/30까지 떨어졌다.
  - 공중 개방 성공 패턴(#21·#41)이 사라질 수 있다.
  - 실물 공중 개방은 관절 자세·시간 분포 밖 문제(W7 ①-b)가 그대로 남는다.
- 실물 판정 방법(제안):
  - 같은 4포즈에서 none / comp를 교대로 실행하고, 로그 `est_x − FK gp_x`의 높이별 차이가 ±3 mm 안으로 줄었는지 확인한다(`inhand_bias_vs_z.py`).
  - 판 근처 추정 x가 0.39~0.40인지, 개방 여부를 본다.
  - 공중 개방 회차가 줄면 즉시 none으로 되돌린다.
- 머지 위험도: **One-way 성격**(관측 입력 경로)이지만 기본 none이므로 이 커밋 자체는 Two-way door다. 켜는 결정은 사람 리뷰가 필요하다.

## 5. 산출물 (`termproject/`에서 실행, `inhand_run.sh "<명령>"`으로 WSL venv 설정)

- `inhand_replay.py` → `inhand_replay.json`, `.log`. 첫 hold 전용 판은 `*_v1_hold_only.*`다.
- `inhand_sim.py [--zero-fixed-bias] [--faults none hb]` → `inhand_sim/`(+8 조건), `inhand_sim_zb/`(0 조건)의 `results.json`과 `.log`. 첫 판은 `inhand_sim/results_v1_hold_only.json`, `inhand_sim_v1_hold_only.log`다.
- `inhand_tests.sh`: 관련 단위 테스트 묶음. `inhand_dod_fast.sh`: DoD fast.
- 불확실성:
  - 시뮬 표본은 포즈당 5시드다.
  - 시뮬 높이 편향은 x 방향 상수 램프 모델이다. 실물은 회차별로 −2.7~−8.4 mm, 구간별로 다르다.
  - parallax 보정과 comp가 함께 쓰이는 경우는 시뮬에 없다(시뮬 parallax 꺼짐). 실물 d_corr 값(parallax 적용)에 맞춘 상수라는 점에만 기대고 있다.
