# real/lab — T1 실습 측정 묶음 (D4 → D1 → D2 → D5, D6 경로 지연 동시 기록)

다음 실습에서 서보 모델 재피팅용 실측을 40분 안에 끝내기 위한 도구다. 절차는 [docs/25 §7](../../../docs/25_앞접근_실습절차서.md) 에 있다.

| 파일 | 역할 | 실행 위치 |
|---|---|---|
| `arm_io_variants.py` | `joints.yaml` 원본에서 키만 덮어쓴 사본 생성 + 검증 (변형 값의 **단일 출처** `VARIANTS`) | PC (Jetson 에서도 가능, 표준 라이브러리 + PyYAML) |
| `t1_measure.py` | 단계 순서·예상 시간(`plan`), 단계 실행(`run <단계>`: Jetson 명령·기대 시작 로그 표시 → `tools.servo_step_test`) | PC (ROS 2) |
| `path_latency.py` | D6 경로 지연 분해: `record`(PC 기록기), `probe`(servo_step_test 콜백 시각), `offset`(Jetson−PC 시계 차), `analyze`, `fake-arm`(오프라인 시연용) | PC (ROS 2) / 분석은 WSL 가능 |
| `d5_analyze.py` | 계단 CSV → 변형별 τ·지연 D·띠 비교 표 (`tools.servo_identify` 피팅 + `servo_step_test.analyze_step_csv` 재사용) | PC 또는 WSL |

## 설정 변형

| 태그 | 덮어쓰는 키 | 값 | 용도 |
|---|---|---|---|
| `base` | 없음 (원본과 바이트 동일) | 50 Hz, 550, 12 | 기준 |
| `a30` | `feetech.write_acceleration` | 30 | 12/07 가속도 |
| `a0` | `feetech.write_acceleration` | 0 | 최대 가속(추정) |
| `s1500` | `feetech.write_speed` | 1500 | 서보 속도 상한 완화 |
| `hz100` | `control_hz` | 100.0 | D4 |
| `c1207` | 위 세 키 | 30 Hz, 3000, 30 | 12/07 로그 재생 전용 (기본 생성 안 함, 실물 배포 금지) |

- `write_speed` 단위는 step/s 다(4096 step/rev, `joints.yaml` 주석: 550 ≈ 0.84 rad/s). 1500 ≈ 2.3 rad/s.
- `write_acceleration` 은 레지스터 값 0~254 다(`load_joint_config` 가 클램프). **단위와 0 의 뜻은 저장소에 근거가 없어 미확인이다.** 흔히 인용되는 Feetech STS 사양은 1 = 100 step/s², 0 = 가속 제한 없음이다. D5 의 a0 결과로 확인한다.
- 두 값 모두 `arm_io` 가 쓸 때마다 `WritePosEx(id, pos, speed, acc)` 인자로 보낸다(`hardware_interface.write_positions`). 따라서 변형 없이 재시작하면 현행 값으로 돌아간다. EEPROM 은 쓰지 않는다.
- Jetson 적용: `ARM_IO_CONFIG=~/arm_io_lab/joints_<tag>.yaml ros2 run termproject_hw arm_io`. 시작 로그 `[arm_io] config=… control_hz=… write_speed=… write_acceleration=…` 로 확인한다. 롤백은 변수 없이 재시작하는 것이다.

## 사본 배포

```
cd termproject
ssh <user>@<jetson> cat ~/termproject_ws/src/termproject_hw/config/joints.yaml \
  | diff --strip-trailing-cr - jetson_ws/src/termproject_hw/config/joints.yaml   # 출력 없어야 함
python3 real/lab/arm_io_variants.py --out-dir ~/arm_io_lab     # 변형마다 diff 1줄 + load_joint_config 값 출력
scp -r ~/arm_io_lab <user>@<jetson>:~/
```
생성 결과 (12/09, WSL; `diff 원본 사본`):
```
a30:   83c83 <   write_acceleration: 12  >   write_acceleration: 30
a0:    83c83 <   write_acceleration: 12  >   write_acceleration: 0
s1500: 81c81 <   write_speed: 550        >   write_speed: 1500
hz100: 58c58 < control_hz: 50.0          > control_hz: 100.0
base:  cmp 결과 바이트 동일
```

## CSV 이름, 재생 설정 사본, 결합도

- 계단 CSV 는 `logs/real/servo_step_<exp>_<variant>_<YYYYmmdd_HHMMSS>.csv` 로 저장된다(exp = D1, D2, D2reach, D4, D5).
- `t1_measure run` 은 그 옆에 `<같은 이름>.joints.yaml` 을 남긴다. 그때 Jetson 이 쓴 사본과 같은 내용이다(같은 원본 + 같은 덮어쓰기, 원본 일치는 배포 단계에서 확인). 재생은 반드시 이 사본의 설정으로 한다.
  - `d5_analyze` 가 재생 설정을 고르는 순서: `--variant` → 옆 사본 → 파일 이름 태그 → 태그 없는 12/07 로그는 `c1207`. 어느 것도 없으면 오류를 낸다.
  - `tools.servo_identify` 는 지금(12/09) 새 로그를 **모두 현재 `joints.yaml`(50 Hz, 550/12)** 로 재생한다. W-B 가 joints 설정 경로 옵션(가칭 `--joints-config`)을 추가하는 중이다. **12/09 현재 이 옵션은 아직 없다.**
  - 옵션이 생기기 전에는 재피팅(`--refit`)에 `base` 로그(D1, D2, D2reach)만 넣는다. 옵션이 생기면 변형 로그는 변형마다 따로 피팅한다: `--refit <csv> --joints-config <csv 이름>.joints.yaml --out <별도 경로>`.
- 잘못된 설정으로 재생하면 τ 가 위로 치우친다. 12/07 로그를 c1207(30 Hz) 대신 base(50 Hz)로 재생해 보면 τ 가 elbow +0.01~0.02 s, lift +0.03 s 커진다(아래 시연과 같은 명령에 `--variant base`).

## 예상 소요 (`python3 real/lab/t1_measure.py plan`)

| 단계 | 변형 | 계단 | 측정 s | 재시작 s | 누계 분 |
|---|---|---|---|---|---|
| D4 | hz100 | 16 | 47 | 45 | 1.9 |
| D1 | base | 36 | 87 | 45 | 4.4 |
| D2 | base | 24 | 59 | 0 | 5.7 |
| D2reach | base | 24 | 59 | 0 | 7.0 |
| D5-a30 | a30 | 16 | 40 | 45 | 8.8 |
| D5-s1500 | s1500 | 16 | 40 | 45 | 10.5 |
| D5-a0 | a0 | 16 | 40 | 45 | 12.3 |
| D5-base | base | 16 | 40 | 45 | 14.0 |
| 롤백 | base | | | 45 | 14.8 |

측정 14.8분과 고정 12분(사본 배포 5, 재피팅 2, D5 분석 2, D6 시계 차 2회·Jetson 로그 scp·분석 3)을 더해 **약 27분**이다(예산 40분, 여유 13분). D6 기록기·probe 는 모든 단계에 얹혀 돌기 때문에 팔 시간은 늘지 않는다. 가정은 다음과 같다. 12/07 실측 2.32 s/계단(`servo_step_20261207_210220.csv`, 36계단 83.3 s), 재시작 45 s, 단계당 조작 20 s.

## D5 진폭: 0.03·0.06 을 2회

오프라인 확인(12/07 로그 2개, 같은 Jetson 설정)에서 0.005~0.02 rad 계단은 띠(lift ~0.08, elbow ~0.04 rad) 안에 머물러 τ 를 정하지 못했다. 전 진폭으로 피팅하면 lift τ 범위가 0.04~0.30 s 로 넓다. 띠를 넘는 0.03·0.06 만 쓰면 범위가 좁아진다. 0.01·0.03·0.06 대신 0.03·0.06 을 2회 반복한다(같은 시간에 정보가 있는 계단이 2배다).

## 오프라인 시연 (12/07 로그를 c1207 = 30 Hz·3000·30 으로 재생, 기본 진폭 0.03 0.06)

```
python3 real/lab/d5_analyze.py logs/real/servo_step_20261207_190234.csv logs/real/servo_step_20261207_210220.csv
variant    exp       hz   spd  acc joint           n    D s  tau s  D+tau     tau 10%범위     band lo..hi   rmse    t90  lag
c1207      -         30  3000   30 elbow_flex      4  0.375  0.060  0.435  0.07.. 0.10  +0.000..+0.043   2.65  0.594    9
c1207      -         30  3000   30 shoulder_lift   4  0.450  0.070  0.520  0.07.. 0.15  -0.005..+0.077   3.50  0.485  6.5
c1207      -         30  3000   30 elbow_flex      4  0.237  0.070  0.307  0.04.. 0.07  +0.000..+0.043   2.24  0.476    6
c1207      -         30  3000   30 shoulder_lift   4  0.325  0.100  0.425  0.10.. 0.15  -0.005..+0.077   2.71  0.729   12
```
(위 두 줄 = 19:02 로그, 아래 두 줄 = 21:02 로그. 실행 약 20 s.)

열 설명:
- `D`, `tau`: M1(방향성 띠) 피팅값이다. `tau 10%범위` 는 1단계 격자에서 비용 ≤ 1.1×최소인 범위다. 최적값은 세밀화 격자(0.01 s)라서 범위 밖에 올 수 있다.
- `t90`: 명령부터 90 % 도달까지 걸린 시간의 중앙값이다(모형 없음).
- `lag`: 첫 움직임까지의 표본 수(20 Hz)다.

읽는 법 (같은 설정 반복의 잡음 수준):
- τ 는 반복 간 0.01~0.03 s 차이로 재현된다(elbow 0.06/0.07, lift 0.07/0.10).
- D 는 0.09~0.14 s 차이로 흔들린다. 변형 효과는 τ 와 `t90` 으로 보고, 그 차이가 D2 와 D5-base 사이의 반복 차이보다 클 때만 인정한다.
- **주의.** 계단만으로 피팅하면 D ≈ 0.24~0.45 s, τ ≈ 0.06~0.10 s 가 나온다. 반면 `real/config/servo_fit.yaml`(주행 로그 포함)은 D 0.05 s, τ 0.12~0.16 s 다. 같은 서보에서 지연/τ 분할이 데이터셋에 따라 다르다. 변형 비교는 같은 방법(이 도구) 안에서만 한다.

## D6 경로 지연 (`path_latency.py`)

계단 시험 경로의 시각을 같은 시계로 남긴다. jetson_ws 는 바꾸지 않는다. probe 는 도구 코드를 바꾸지 않고 콜백만 감싼다(12/09 도구 수정 뒤에도 그대로 쓴다; `--module` 로 다른 사본 비교 가능).

| 시각 | 출처 (코드) | 시계 |
|---|---|---|
| 명령 발행 | `/joint_targets` header.stamp (`servo_step_test.send_pol`, 발행 직전 `get_clock().now()`) | PC |
| arm_io 수신 | `arm_io._on_target` 의 INFO 로그 `Accepted real-arm target: …` (메시지마다, 값은 소수 3자리). `RCUTILS_CONSOLE_OUTPUT_FORMAT` 로 `{time}` 을 넣고 `tee -i` 로 저장 | Jetson |
| 서보 쓰기 | **기록 없음.** 수신 뒤 다음 제어 틱(≤ 1/control_hz) | — |
| 측정 | `/real/joint_states` header.stamp (`_read_and_publish`, 읽기를 마친 뒤 찍음, 20 Hz) | Jetson |
| PC 수신 | 기록기 콜백 (`record`, 모든 콜백을 바로 처리) | PC |
| 도구가 본 시각 | probe: `servo_step_test` 구독 콜백 시각 (`rclpy.node.Node.create_subscription` 을 감쌈) | PC |

시계 차 `offset` 은 ssh 한 세션 안에서 50번 왕복해 잰다. RTT 하위 20 % 표본의 중앙값을 쓴다. PC 시계끼리 비교하는 `pc_total`, `tool_wait`, `tool_minus_pc` 와 Jetson 시계끼리 비교하는 `plant_leg` 는 시계 차가 필요 없다.

### 원인 (코드 확인 → 12/09 수정)
- **12/09 이전 계단 로그(`servo_step_*`, `gripper_timing_*`, `occlusion_map_*`)는 spin_once 큐 적체를 포함한다.** 측정이 최대 약 0.5 s 늦게 기록됐다. 12/09 에 세 도구를 고쳤다(`tools.servo_step_test.spin_drain`: 루프마다 대기 콜백을 모두 처리, CSV 끝에 `meas_stamp`·`cmd_stamp` 열 추가). 가짜 팔 A/B 결과: 도구 안 대기 중앙값 0.42~0.44 → 0.018~0.023 s. 즉시 따라가는 팔인데도 계단 피팅 D 가 수정 전 0.19~0.39 s, 수정 후 0.00 s 였다. 옛 계단 로그의 D 는 쓰지 않는다.

| 가짜 팔 (지연 0), lift·elbow 16계단, load 6.6~8.3 | tool_wait 중앙값 / p90 / 최대 [s] | tool_minus_pc [s] | 도구 첫 움직임 [s] | d5_analyze D (lift / elbow) [s] |
|---|---|---|---|---|
| 수정 전 1 | 0.444 / 0.472 / 0.500 | 0.465 | 0.502 | 0.250 / 0.388 |
| 수정 전 2 | 0.415 / 0.473 / 0.500 | 0.438 | 0.477 | 0.188 / 0.388 |
| 수정 후 1 | 0.018 / 0.031 / 0.099 | 0.015 | 0.050 | — |
| 수정 후 2 | 0.023 / 0.032 / 0.397* | 0.026 | 0.050 | 0.000 / 0.000 |

\* 시작 직후 첫 `spin_drain` 이 노드 생성 중 쌓인 메시지 7개를 한 번에 비운 값이다(계단 시작 전). 그 뒤 최대는 0.08 s 다.

아래는 수정 전 기록이다.
- `servo_step_test` 는 50 ms 루프마다 `rclpy.spin_once(node, timeout_sec=0.01)` 를 한 번 호출한다(tools/servo_step_test.py 572·603행). 그래서 루프당 측정 콜백을 최대 1개만 처리한다.
- Jetson 은 측정을 20 Hz 로 발행한다. 시험 자세로 이동할 때는 루프가 `spin_once(0.02)` + `sleep(dt)` 라서 주기가 50 ms 보다 길다. 그 사이 메시지가 구독 큐(KEEP_LAST 10 = 최대 0.5 s)에 쌓이고 이후에도 줄지 않는다.
- `policy_runner` 는 `rclpy.spin` 으로 모든 콜백을 처리하므로 이 적체가 없다. 주행 로그 피팅(D 0.05 s)과 계단 피팅(D 0.25~0.30 s)이 다른 이유를 설명할 수 있다.
- `gripper_timing.py`, `lab_occlusion_map.py` 도 같은 패턴이다.

### 오프라인 시연 (WSL ROS jazzy, 지연 0 인 `fake-arm` + 실제 `servo_step_test`, `t1_measure run D5-base --yes`)
```
n_events: 32            # 계단 16 + settle 복귀 16
pc_total_med_s: 0.0266  # PC 발행 → 움직인 측정 PC 수신
pc_total_p90_s: 0.0438
cmd_leg_med_s: 0.0181
plant_leg_med_s: 0.0072
state_leg_med_s: 0.001
tool_wait_med_s: 0.1812 # 같은 측정 메시지가 servo_step_test 안에서 기다린 시간
tool_wait_p90_s: 0.3756
tool_wait_max_s: 0.4139
tool_first_move_med_s: 0.2265   # 도구 CSV 의 첫 움직임 (명령 기준)
tool_minus_pc_s: 0.1999
```
- 서보가 즉시 따라가도 도구 CSV 에서는 움직임이 0.20 s 늦게 보인다. W-B 의 계단 피팅 D 와 주행 피팅 D 의 차이(약 0.2 s)와 같은 크기다.
- 같은 시험을 CPU 부하(load 8~10, 다른 워커 시뮬)에서 두 번 더 돌렸다. `tool_wait` 중앙값은 0.05 / 0.085 s, 최대는 0.18 / 0.49 s 였다. 다만 두 회차 모두 가짜 팔이 굶어(측정 주기 최대 0.4 s) 도중에 `joint_states 타임아웃`으로 멈췄다. 큐 적체의 크기는 부하와 시점에 따라 변한다.
- 실물에서 같은 값이 나오는지는 D6 로 확인한다(docs/25 §7-7).

### 사용
```
python3 real/lab/path_latency.py offset --host <user>@<jetson> --out logs/real/clock_offset_start.yaml
python3 real/lab/t1_measure.py run D2          # 기록기·probe 자동 (끄기: --no-latency)
scp <user>@<jetson>:~/arm_io_lab/arm_io_*.log logs/real/
python3 real/lab/path_latency.py analyze --rec logs/real/latency_<tag>.csv --probe logs/real/probe_<tag>.csv   --step-csv logs/real/servo_step_<tag>.csv --arm-log logs/real/arm_io_<variant>_<시각>.log   --offset logs/real/clock_offset_start.yaml --joints shoulder_lift elbow_flex
```
오프라인 재현 (WSL, `source /opt/ros/jazzy/setup.bash`, venv 파이썬에 `PYTHONPATH=$PWD:$PYTHONPATH`, `ROS_DOMAIN_ID` 를 따로 지정):
```
RCUTILS_CONSOLE_OUTPUT_FORMAT='[{severity}] [{time}] [{name}]: {message}' python real/lab/path_latency.py fake-arm > /tmp/fake.log 2>&1 &
python real/lab/t1_measure.py run D5-base --yes      # logs/real 에 시험 파일이 생기므로 끝나면 지운다
python real/lab/path_latency.py analyze --rec logs/real/latency_<tag>.csv --probe logs/real/probe_<tag>.csv   --step-csv logs/real/servo_step_<tag>.csv --arm-log /tmp/fake.log --offset 0 --joints shoulder_lift elbow_flex
```

## 자체 시험

```
python3 real/lab/arm_io_variants.py --selftest        # arm_io_variants selftest OK
python3 -m tools.servo_step_test --selftest           # SELFTEST PASS ...
python3 real/lab/t1_measure.py run D5-a30 --dry-run   # 명령·기대 로그·사본 경로만 출력
python3 real/lab/path_latency.py --selftest           # 합성 자료 구간 분해 + 로컬 시계 차 → path_latency selftest OK
python3 real/lab/arm_io_variants.py --tags c1207 --out-dir /tmp/arm_io_off   # 12/07 재생용 사본 (diff 3줄)
```
