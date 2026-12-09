# band 보상 실물 첫 켜기 안전 절차 (T5)

Jetson `deadband_comp.mode: band`(비대칭 띠 역보상 + 선택 τ 앞먹임)를 실물에서 **처음** 켤 때만 따르는 절차다.
원본 `jetson_ws/src/termproject_hw/config/joints.yaml` 은 계속 `mode: "off"` 이고, band 는 생성된 사본을
`ARM_IO_CONFIG` 로 줄 때만 켜진다.

## 0. 왜 절차가 필요한가 (시뮬 근거, W12 `README.md`)
- 띠가 없는(이상) 서보에 band 를 켜면 r1 **10/10 → 0/10**. 추종 오차 3.37 → 12.08 mrad, 과주행 0.014 → **0.086 rad**
  (`summary_iso_r1.yaml`, ideal suite, tick vs band).
- 실제로 띠가 있는 서보(`real_fit_db`)에 켜면 추종 오차 7.28 → 3.81 mrad, 과주행 0.033 → 0.020 rad 로 줄어든다(같은 파일).
- 즉 band 는 **실측 띠가 맞을 때만** 이득이고, 틀리면 띠 폭만큼(lift 최대 +0.08 rad) 반대로 밀어 과주행한다.
- 측정 관절만 보상(pan·wrist_flex 미측정 = 0)이면 r1·r1cmd·v2b 모두 0/10 (`summary_ws.yaml`). **D1(pan·wrist_flex 계단) 후 재피팅이 전제.**

## 1. 전제 조건 (하나라도 아니면 켜지 않는다)
1. 당일 계단 측정 D1·D2 를 했고, 그 CSV 로 `python -m tools.lab_decide <csv...>` 를 돌려 권고가 **band on, 판정 pass** 다.
   `decision.md` 의 경고에 미측정 관절이 없다(`make_band_comp` 가 `[경고] 미측정` 을 찍지 않음).
2. 사본은 생성기로만 만든다: `<out>/joints_band.yaml` (손 편집 금지). 수치 출처 = 그날 재피팅 `servo_fit.yaml` 하나.
3. 사본의 `control_hz` 가 D4 결과와 같다(100 Hz 통과 시 100, 아니면 `--hz 50` 으로 다시 생성).
4. **단일 소유자**: band 를 켠 실행에서는 러너 `trim_ki: 0` (같은 띠를 PC trim 과 Jetson band 가 이중 보상 금지).
   시뮬 판정도 `raw+chc+freeze`(trim 끔) 조건이다. 다른 Jetson 보상 모드(adaptive 등)는 같은 블록의 `mode` 하나라 동시에 켤 수 없다.

## 2. 켜기
```
# PC → Jetson 으로 사본 복사 (예: ~/joints_band.yaml)
ARM_IO_CONFIG=~/joints_band.yaml ros2 run termproject_hw arm_io
```
- 시작 로그 `[arm_io] config=~/joints_band.yaml ... control_hz=<D4 값> write_speed=550 write_acceleration=12` 를 확인한다.
  config 경로가 패키지 기본 경로로 나오면 환경변수가 안 들어간 것이다 — 멈춘다.

## 3. 1단계: 공중, 큐브 없음, `policy_runner` 끔
1. 손을 E-stop/전원 근처에 두고, 첫 1분은 큐브와 작업대 물건을 치운다.
2. **계단 왕복**(band on 그대로): D2 와 같은 명령으로 lift·elbow 계단을 다시 잰다.
   ```
   python3 -m tools.servo_step_test --joints shoulder_lift elbow_flex --amplitudes 0.01 0.02 0.04 --yes
   python3 -m tools.servo_step_test --joints shoulder_pan wrist_flex --amplitudes 0.01 0.02 0.04 --yes
   ```
3. **ready 왕복 2회**(docs/25 §2 1단계 동작). 정지마다 3 s 관찰.
4. 아래 기준을 band off(같은 날 D2) 값과 나란히 기록한다.

| 지표 | 실물 측정 | 통과 기준 | 시뮬 대응 |
|---|---|---|---|
| 정지 오차 (lift·elbow) | 계단 YAML `ss_error_mean_rad`, 정지 3 s 평균 \|q − cmd\| | **≤ 0.015 rad** 이고 band off 값보다 작다 (off 는 띠 중심 ≈ 0.02~0.04) | `jet_track_err_mrad`: 띠 맞음 3.8, 이상 서보 12.1 mrad |
| 과주행 | 계단에서 명령을 이동 방향으로 지나친 최대량 (q_final − cmd)·sign(Δ) | **≤ 0.025 rad** (모든 관절) | `jet_overshoot_rad`: 띠 맞음 0.020, 이상 서보 0.086 rad |
| 정지 진동 | 정지 중 같은 관절 ±0.01 rad 이상 왕복 | **0 회** | `rev_eps_rad` 0.005 히스테리시스 |
| 소음·떨림 | 귀·영상 | 서보 버징·떨림 없음 | `jet_write_rev_s` |
| pan·wrist_flex | 위 두 번째 계단 | 정지 오차·과주행 기준 동일 | 미측정이면 이 절차 자체를 하지 않음 |

- 과주행이 0.025 rad 를 넘거나 정지 오차가 off 보다 크면 **띠 모델이 실물과 다르다**(띠가 작거나 없다) → 4절 롤백.
- 판정이 애매하면(기준의 ±20 %) 켜지 않는다. band off 가 기본이다.

## 4. 롤백 (즉시, 어느 단계에서든)
1. `arm_io` 를 Ctrl+C 로 끈다(현재 자세 유지).
2. `ARM_IO_CONFIG` 를 지우고 재시작: `unset ARM_IO_CONFIG && ros2 run termproject_hw arm_io`.
   로그의 config 경로가 패키지 기본 `config/joints.yaml` 이고 `mode: off` 인지 확인.
3. 러너 `trim_ki` 를 real.yaml 값(4.5)으로 되돌린다(이 실행에서만 0 으로 줬던 것).
4. 기록: 실패한 지표, 계단 CSV, `decision.md` 경로를 `docs/27` 실측 기록에 남긴다.

## 5. 통과 시 정식 회차
- `decision.md` 권고 정책으로 docs/25 §2 의 2·3단계(큐브 단일 파지 → 운반·놓기)를 진행한다. 러너 `trim_ki: 0` 유지.
- 첫 파지 3회에서 운반 중 x 과주행(목표 0.39 m 지나침, 시뮬 `timeout_carrying` 기전)과 접근 정체를 off 기준선과 비교한다.
- 회차 중 떨림·소음·과주행이 보이면 4절 롤백 후 band off 로 같은 정책을 이어간다.
