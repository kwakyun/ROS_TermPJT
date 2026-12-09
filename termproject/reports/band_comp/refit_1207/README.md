# 12/07 로그 재피팅: 로그 당시 Jetson 설정으로 τ 검증 (2026-12-09)

원본 `real/config/servo_fit.yaml` 은 고치지 않았다. 모두 `tools/servo_identify.py` 출력이다.

## servo_fit.yaml(12/08 피팅)은 어떤 설정으로 재생됐나
- 기본 피팅 경로(`--refit` 없음)는 `joints.yaml` 을 읽지 않는다. 로그별 상수 `JETSON_1207`(control_hz 30, write_speed 3000,
  가속도 30, `jetson_for()`)로 재생한다. `servo_fit.yaml` 의 `sources.jetson_at_log` 가 같은 값을 기록한다.
- `joints.yaml` 은 31c9cd5(12/08 00:45) 이후 50 Hz / 550 / 12 였다. 하지만 `--refit` 로그에만 적용되므로 12/08 피팅에는 영향이 없다.
- 확인: 현재 코드로 기본 피팅을 다시 돌린 `full_default/servo_fit.yaml` 이 `servo_fit.yaml` 과 수치가 같다(차이는 새 출처 키 `refit_jetson` 와 `fit_joints` 뿐).

## 계단만 30 Hz/3000/30 으로 재피팅 (`--refit-only --joints-override control_hz=30,write_speed=3000,write_acceleration=30`)
M1, 단위 s(괄호 = 비용 ≤ 1.1×최소 범위)

| 피팅 | lift D | lift τ | elbow D | elbow τ | wrist_roll D | wrist_roll τ | 계단 RMSE lift/elbow [mrad] |
|---|---|---|---|---|---|---|---|
| servo_fit.yaml (12/08 = 계단 210220 ×3 + 주행 7개) | 0.05 [0, 0.15] | **0.16** [0.07, 0.22] | 0.05 | **0.12** [0.02, 0.15] | 0.35 | 0.15 | 8.3 / 6.0 |
| `step_210220_30hz` (계단 210220 만) | 0.25 [0.20, 0.325] | **0.20** [0.10, 0.30] | 0.25 | **0.04** [0.04, 0.10] | 0.54 | 0.06 | 4.7 / 2.3 |
| `step_both_30hz` (계단 190234 + 210220) | 0.30 [0.20, 0.35] | **0.22** [0.15, 0.30] | 0.30 | **0.07** [0.07, 0.10] | 0.36 | 0.32 | 4.9 / 3.6 |
| 참고: 같은 두 로그, 50 Hz 원본 joints.yaml로 재생 (W-B 드라이런) | 0.25 | 0.28 | 0.29 | 0.08 | 0.40 | 0.32 | — |

## 해석
- 30 Hz 사본으로 재생해도 lift τ 는 0.16 이 아니라 **0.20~0.22** 이다. 계단만으로 피팅하면 순수 지연 D 가 **0.25~0.30 s** 로 크게 나온다(12/08 은 0.05 s).
- elbow τ 0.04~0.07 은 W-C 의 계단별 재생값(0.06~0.07)과 맞는다. lift 는 τ 와 D 가 서로 바꿔 먹는다: 불확실 범위가 τ [0.10, 0.30], D [0.20, 0.35].
- 12/08 피팅의 D 0.05 와 τ 0.16 은 주행 로그 7개가 정한 값이다. 계단 자료는 D 가 더 크고 elbow τ 는 더 작은 쪽을 고른다(계단 RMSE 8.3 → 4.7 mrad).
  두 자료가 말하는 지연 구조가 다르다. 계단 시험 경로(servo_step_test → /joint_targets → arm_io)에는 주행 로그보다 지연이 약 0.2 s 더 있을 가능성이 있다.
- 판정 영향: real_fit 플랜트의 "τ 지배" 결론(W12)은 τ 0.16 / 0.12 에 기댄다. 계단 기준이면 elbow τ 는 1/2~1/3 로 작고 lift τ 는 비슷하거나 크다. 대신 D 가 5~6배다.
  W12 에서 D 50 ms 는 무해했지만 D 0.25 s 는 시험하지 않았다. 다음 판정에서는 D 와 τ 를 한 쌍으로 봐야 한다.
- 실습 당일 재피팅은 계단을 찍은 Jetson 설정과 같은 값을 `--joints-override`(또는 `--joints-config`)로 줘야 한다. 50 Hz 와 30 Hz 차이만으로 lift τ 가 0.28 → 0.22 로 바뀌었다.

## 재현
```
python -m tools.servo_identify --refit-only --refit logs/real/servo_step_20261207_210220.csv \
  --joints-override control_hz=30,write_speed=3000,write_acceleration=30 \
  --out reports/band_comp/refit_1207/step_210220_30hz/servo_fit.yaml --report-dir reports/band_comp/refit_1207/step_210220_30hz
python -m tools.servo_identify --out reports/band_comp/refit_1207/full_default/servo_fit.yaml --report-dir reports/band_comp/refit_1207/full_default
```
`write_speed` 와 가속도는 출처에만 기록되고 재생에는 쓰이지 않는다. 재생에 들어가는 값은 control_hz, max_vel, max_target_jump 다.

## 후속: 계단 측정 경로 지연 분리 (2026-12-09, docs/25 §7-7)
W-C 가 `real/lab/path_latency.py` 로 확인했다. `servo_step_test` 는 50 ms 루프마다 `spin_once` 를 한 번만 부른다. 그래서 측정 콜백이 큐에 쌓이고,
계단 CSV 에 인위 지연이 섞인다(중앙값 0.18 s, 최대 0.41 s). 12/08 `servo_fit.yaml` 은 계단 210220 을 가중 3 으로 넣었으므로 D·τ 가 이 지연에 오염됐을 수 있다.

변형 (모두 기본 경로 = 12/07 상수 30 Hz/3000/30 재생, 주행 7 + 홀드아웃 3 + 계단 210220, 원본 servo_fit.yaml 불변):
- `drive_only/`: `--step-weight 0`. 피팅에는 주행 로그만 쓴다. 계단은 평가와 measured 판정에만 쓰므로 measured 는 12/08 과 같다.
- `steppd_<S>/`: `--step-path-delay S`. 계단 구간에만 측정 경로 지연 S 를 더해 재생한다(서보 D 와 분리, 가중 3 유지).
  S 는 외부 1차원 탐색으로 정한다(0.10~0.45 s). 큐 지연은 회차마다 변하므로(0.18~0.41) 상수 S 는 근사다.

M1 채택(전부 M1). RMSE 단위 mrad: 계단 / 주행 피팅 / 주행 홀드아웃. D·τ 단위 s.

| 피팅 | 관절 | D | τ | 띠 [lo, hi] rad | 계단 | 피팅 | 홀드아웃 |
|---|---|---|---|---|---|---|---|
| **servo_fit.yaml (12/08)** | lift | 0.050 | **0.160** | [+0.005, +0.080] | 8.3 | 7.6 | 2.6 |
| | elbow | 0.050 | **0.120** | [0.000, +0.040] | 6.0 | 6.8 | 1.6 |
| | wrist_roll | 0.350 | 0.150 | [−0.010, +0.0125] | 3.9 | 11.4 | 9.2 |
| **drive_only** | lift | 0.037 | **0.090** | [+0.005, **+0.030**] | 26.9 | 3.8 | **1.4** |
| | elbow | 0.075 | **0.050** | [−0.005, +0.040] | 8.2 | 5.0 | **1.4** |
| | wrist_roll | 0.138 | 0.050 | [−0.0125, +0.015] | 9.2 | 2.0 | **2.3** |
| steppd_0.10 | lift / elbow / roll | 0.05 / 0.05 / 0.35 | 0.14 / 0.10 / 0.09 | lift hi +0.0775 | 6.6 / 3.6 / 2.8 | 6.0 / 5.5 / 10.0 | 2.2 / 1.4 / 8.3 |
| steppd_0.14 | lift / elbow / roll | 0.075 / 0.05 / 0.35 | 0.10 / 0.08 / 0.07 | 〃 | 6.1 / 2.8 / 2.2 | 5.6 / 5.5 / 9.7 | 2.1 / 1.6 / 7.8 |
| **steppd_0.18** (측정 중앙값) | lift / elbow / roll | 0.05 / 0.075 / 0.30 | **0.12 / 0.04** / 0.07 | [+0.005, +0.0775] / [0, +0.0425] / [−0.01, +0.0125] | 5.7 / **2.3** / 2.4 | 4.7 / 5.4 / 7.9 | 1.8 / 1.6 / 6.6 |
| steppd_0.22 | lift / elbow / roll | 0.10 / 0.075 / 0.25 | 0.07 / 0.03 / 0.10 | 〃 | 5.0 / 2.6 / 2.1 | 4.6 / 5.5 / 6.9 | 1.9 / 1.6 / 6.0 |
| steppd_0.25 | lift / elbow / roll | 0.00 / 0.037 / 0.25 | 0.16 / 0.05 / 0.07 | 〃 | 4.7 / 3.0 / 1.9 | 4.3 / 5.8 / 6.2 | 1.6 / 1.8 / 5.5 |
| steppd_0.30 | lift / elbow / roll | 0.00 / 0.00 / 0.175 | 0.15 / 0.10 / 0.10 | 〃 | 4.7 / 4.3 / 1.9 | 4.1 / 6.1 / 4.3 | 1.5 / 2.0 / 4.5 |
| steppd_0.35 | lift / elbow / roll | 0.013 / 0.013 / 0.15 | 0.12 / 0.06 / 0.09 | 〃 | 5.0 / 5.6 / 1.6 | 4.0 / 7.3 / 2.9 | 1.4 / 2.2 / 3.6 |
| steppd_0.45 | lift / elbow / roll | 0.013 / 0.013 / 0.075 | 0.10 / 0.06 / 0.09 | 〃 | 6.9 / 8.7 / 1.5 | 4.8 / 7.0 / 3.3 | 1.4 / 2.0 / 2.7 |

정규화 비용 합(M1, 피팅 구간, ideal 대비): 12/08 0.957 → drive_only 0.928. steppd 는 0.10 → 0.45 에서 0.819, 0.777, 0.722, 0.682, 0.653, 0.618, **0.601 (0.35)**, 0.658 이다.

### 해석
1. **12/08 τ(lift 0.16, elbow 0.12)는 계단 경로 지연에 부풀려진 값이다.** 경로 지연을 빼거나(drive_only) 측정 중앙값 0.18 s 로 분리하면
   lift τ 0.09~0.12, elbow τ 0.04~0.05 가 나온다. W-C 의 계단별 재생값(lift 0.07~0.10, elbow 0.06~0.07)과 같은 범위다. 실효 지연 D+τ 도 줄어든다:
   lift 0.21 → 0.13~0.17 s, elbow 0.17 → 0.115~0.125 s.
2. 주행 홀드아웃도 함께 좋아진다. lift 2.6 → 1.4~1.8, wrist_roll 9.2 → 2.3~6.6 mrad. 오염을 빼면 처음 보는 주행 로그 예측이 낫다.
   12/08 wrist_roll D 0.35 s 도 계단 인공물로 보인다: drive_only 에서는 0.14 s, 경로 지연을 키우면 0.075 s 까지 내려간다.
3. **상수 S 는 하나로 정해지지 않는다.** 관절마다 계단 RMSE 최소점이 다르다: elbow 0.18, lift 0.25~0.30, wrist_roll ≥ 0.45.
   전체 비용 최소(0.35)는 wrist_roll 이 끈다. 큐 지연이 회차·표본마다 변하므로(0.18~0.41 s) 상수 오프셋으로 완전히 분리할 수 없다.
   정확한 분리는 계단 CSV 의 측정 시각을 `/real/joint_states` stamp 로 기록하는 것이다(`servo_step_test` 수정 = 다음 계단 측정부터).
4. **띠는 계단이 정한다.** drive_only 의 lift 띠 위끝은 +0.030 이라 계단 RMSE 가 26.9 mrad 로 무너진다. 주행 로그에는 lift 를 띠 끝까지 미는 반전이 적어
   위끝을 못 본다. 계단이 들어간 모든 변형은 +0.0775~0.080 으로 같다. 띠는 D·τ 오염과 무관하게 안정적이다.

### 다음 판정용 후보 (코디네이터 SERVO_FIT_PATH 평가)
- `steppd_0.18/servo_fit.yaml`: 측정 중앙값 지연을 분리하고 계단 띠를 유지한다. τ lift 0.12, elbow 0.04, D 0.05/0.075. **1순위**.
- `drive_only/servo_fit.yaml`: 오염이 전혀 없는 D·τ(lift 0.09, elbow 0.05)다. 다만 lift 띠가 과소(+0.03)라 띠 결론에는 쓰지 않는다.
- 두 파일 모두 measured 는 12/08 과 같다(pan·wrist_flex 미측정).

재현: `python -m tools.servo_identify --step-path-delay 0.18 --out reports/band_comp/refit_1207/steppd_0.18/servo_fit.yaml --report-dir reports/band_comp/refit_1207/steppd_0.18`
(drive_only 는 `--step-weight 0`).
