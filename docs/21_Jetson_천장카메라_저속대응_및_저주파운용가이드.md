# Jetson 천장 카메라(`/top_cam`) 저속 대응 및 저주파 운용 가이드

> **문서 목적**: Jetson 자체에서 천장 카메라(`/top_cam`)의 프레임률(FPS)이 낮거나 지연이 발생할 때, **그리퍼 카메라 전환·RL 재학습으로 우회하기 전에** 현장에서 즉시 적용할 수 있는 **① Jetson 캡처 원인 진단·복구 절차**, **② 2~5 Hz 저주파 환경에서의 안전한 코드·설정 운용 설계**, **③ 그리퍼 카메라 브랜치 전환 의사결정 기준선**을 정리한다.  
> **대상 코드·설정**: `termproject/real/cube_detector.py`, `termproject/real/policy_runner.py`, `termproject/real/recovery.py`, `termproject/pickplace/observation.py`, `termproject/real/config/real.yaml`, `termproject/real/config/homography.yaml`  
> **카메라 종류 주의 (2026-12-07 확인)**: 실습실 Jetson 천장 카메라는 USB 웹캠이 아니라 **CSI IMX219**(RG10 전용, `nvarguscamerasrc`)다. §2.2(`v4l2-ctl` 노출)·§2.3(MJPG)은 USB 웹캠일 때만 해당하며, CSI 에서는 §2.4(전력 모드)·이중 점유 확인·`nvargus-daemon` 재시작이 우선이다.  
> **연관 문서**: `termproject/jetson_ws/src/termproject_hw` (Jetson 노드), `docs/19_실습전_개선_및_검증_결과.md`, `docs/20_2회차_실습_AZ_절차서.md`

---

## 0. 왜 "그리퍼 카메라 + RL 재학습"보다 `/top_cam` 복구·저주파 대응이 우선인가

1. **현재 정책은 픽셀(이미지)이 아니라 좌표(State) 기반이다**
   - `termproject/pickplace/observation.py`(`build_observation`)와 `termproject/pickplace/controller.py`(`PolicyCore`)는 카메라 영상을 직접 넣는 CNN 정책이 아니라 **`(관절각 6, TCP, 추정 큐브 x/y/yaw)` 30~32차원 벡터**를 입력으로 사용한다.
   - 따라서 카메라 자체의 FPS가 다소 낮더라도 `base_link` 기준 큐브 `(x, y, yaw)`만 정확히 확보되면 검증 완료된 `A_sym_v8` / `B_dr_v8` 정책을 재학습 없이 그대로 사용할 수 있다.
2. **이 태스크는 파지 전까지 큐브가 정지해 있다**
   - 접근·파지·운반의 실시간 폐루프 제어는 카메라가 아니라 **20 Hz `/real/joint_states`(FK)**가 담당한다.
   - 접근 직전(`freeze_vision_dist_m`)과 파지 이후에는 어차피 `CubeEstimator`가 FK 기반으로 큐브를 추적하므로, **2~5 Hz의 저주파 카메라로도 올바른 코드·설정 보정만 거치면 충분히 안정 운용이 가능**하다.
3. **그리퍼 카메라(`front_view`) 전환 및 재학습의 리스크**
   - `robot.xml`의 `front_view`는 `fovy=45.69°`로 시야가 좁아 시작 영역(`X[0.27, 0.33], Y[-0.06, 0.06]`) 사각지대가 생기기 쉽고, 이동 중 실시간 추정을 하려면 Hand-Eye 캘리브레이션과 서보 불감대 오차 증폭 문제를 새로 해결해야 한다.
   - 픽셀 기반 RL 재학습은 조명·색감·렌즈 왜곡으로 인한 Sim2Real 갭이 매우 커 일정 대비 리스크가 높다.

### 전체 대응 흐름 (에스컬레이션 순서)
```text
[0단계] 12/07 실제 원인 2가지 먼저 확인 (§1.0): DDS IP 단편화 유실 / rclpy Image.data bytes 대입
   ↓
[1단계] Jetson 원인 5분 진단 (소스 타이머 / V4L2 포맷·노출 / USB / 전력모드)
   ↓
[2단계] Jetson 캡처 FPS 복구 (MJPG + exposure_dynamic_framerate=0 + BUFFERSIZE=1 + MAXN)
   ├─ 10~30 Hz 회복 시 → 기존 main(A_sym_v8) 그대로 본 실험 진행 (종료)
   ↓
[3단계] 2~5 Hz 지속 시 → 저주파 안전 운용 모드 적용 (파지 중 비전 차단 + WAIT_DETECT/필터 보정)
   ├─ 2~5 Hz & 지연 < 0.5 s 안정 시 → 기존 A_sym_v8로 본 실험 진행 (종료)
   ↓
[4단계] < 1 Hz 또는 수 초 프리징 시(최후 수단) → feat/wrist-cam 브랜치
        (우선순위: 고정 ready_pose 호모그래피 + 기존 A_sym_v8 재사용)
```

---

## 1. 1단계: Jetson `/top_cam` 저속 원인 5분 진단

### 1.0 (2026-12-07 실측) 먼저 확인할 실제 원인 2가지
USB·노출 항목보다 **이 두 가지가 2회차 실습의 실제 원인**이었다. 둘 다 현재 코드에 반영돼 있으므로 최신 코드·환경인지부터 확인한다.

| 원인 | 증상 | 확인 | 조치 (반영 완료) |
|---|---|---|---|
| **① DDS IP 단편화 UDP 유실** | Jetson 로컬은 정상인데 PC 수신만 `/top_cam`(921,600 B/프레임) 0.2~0.5 Hz, 30 KB JPEG 로 줄여도 동일. `/real/joint_states` 같은 소형 토픽은 정상 | 양쪽 `printenv FASTRTPS_DEFAULT_PROFILES_FILE` | `termproject/jetson_ws/fastdds_lan.xml` (`maxMessageSize 1400`, `interfaceWhiteList` 192.168.5.5 / 192.168.5.6 / 127.0.0.1). `pc_env.sh`·`jetson_env.sh` 가 자동 export, T3 `rqt_image_view` 예외 환경도 `FASTRTPS_DEFAULT_PROFILES_FILE=<TP>/jetson_ws/fastdds_lan.xml` 필요. 실습실 IP 가 다르면 XML 주소 수정. 결과 `/top_cam`·`/cube_obs` 20 Hz |
| **② rclpy `Image.data` bytes 대입** | Jetson 로컬 발행 자체가 ~5.6 fps (캡처는 정상) | `top_camera_publisher.py` 의 `msg.data` 대입 방식 | bytes 대입은 프레임당 172 ms → `array.array('B', ...)` 로 0.3 ms, **29.8 fps** |

- WSL mirrored 모드 ↔ Jetson(`wlan0` 공존) 사이에서 단편화된 대용량 UDP 가 유실된 것이 ①의 원인이다. sysctl 수신 버퍼 상향은 시도했으나 **불필요**했다 (Jetson `mon` 계정은 sudo 없음).
- 아래 진단표의 "PC만 1~5 Hz" 행도 먼저 ①을 의심한다. §2.5(Jetson 로컬 검출)는 ① 적용 후에도 느릴 때만 고려한다.

Jetson에서 `top_camera_publisher`만 단독 실행한 상태(PC의 `rqt_image_view`, `cube_detector`는 모두 종료)에서 아래 명령으로 원인을 분별한다.

```bash
# 1) Jetson 로컬 발행 주파수 측정
ros2 topic hz /top_cam -w 30

# 2) 제공 카메라 노드 소스 내 타이머 주기 / OpenCV 옵션 / GUI 호출 여부 확인
grep -rn "create_timer\|VideoCapture\|CAP_PROP\|imshow" ~/termproject_ws/src/termproject_hw/

# 3) 웹캠 지원 포맷·FPS 및 현재 포맷·자동노출 설정 확인
v4l2-ctl -d /dev/video0 --list-formats-ext
v4l2-ctl -d /dev/video0 --get-fmt-video
v4l2-ctl -d /dev/video0 --get-ctrl=exposure_dynamic_framerate,auto_exposure

# 4) Jetson 전력 모드 및 USB 버스 공유 상태 확인
sudo nvpmodel -q
lsusb -t
```

### 진단 결과 판정표

| 확인 항목 | 이상 징후 | 주요 원인 | 대응 |
|---|---|---|---|
| `create_timer(...)` | 주기가 `0.2` (5 Hz) 등 느리게 설정됨 또는 `cv2.imshow` 존재 | 노드 코드 내 발행 주기 제한 / GUI 부하 | **2.1절** 수정 |
| `v4l2-ctl --get-ctrl` | `exposure_dynamic_framerate=1` | 실내 조명에서 웹캠 펌웨어가 노출 확보를 위해 스스로 5~7 fps로 감속 | **2.2절** 해제 |
| `v4l2-ctl --get-fmt-video` | `Pixel Format: 'YUYV'` (비압축) | USB 2.0 대역폭 포화 + OpenCV 내부 4프레임 버퍼 누적 지연 | **2.3절** `MJPG` 전환 |
| `lsusb -t` | 카메라와 `ttyACM0`(로봇팔)가 동일 허브/루트 포트 하위 | USB 대역폭 경합 | **2.3절** 포트 분리 |
| `nvpmodel -q` | 저전력 모드(5W / 7W 등) | CPU 클럭 제한으로 인코딩·ROS 직렬화 지연 | **2.4절** `MAXN` 고정 |
| Jetson `15~30 Hz`, PC만 `0.2~5 Hz` | 로컬은 빠르나 PC 수신만 느림 | DDS IP 단편화 유실(12/07 실제 원인) 또는 비압축 `640×480 bgr8`(~28 MB/s) 대역 병목 | **1.0절 ①** `fastdds_lan.xml` 먼저, 그래도 느리면 **2.5절** |
| Jetson 로컬도 `~5~6 Hz`, 캡처 정상 | 발행 직렬화 지연 | rclpy `Image.data` bytes 대입 (172 ms/프레임) | **1.0절 ②** `array.array('B', ...)` |

---

## 2. 2단계: Jetson 캡처 FPS 복구 절차 (15~30 Hz 회복 목표)

### 2.1 `top_camera_publisher` 타이머 주기 및 GUI 부하 제거
- `termproject_hw/top_camera_publisher.py` 는 `config/camera.yaml` 의 `publish_hz`(기본 20 Hz)로 동작하고 GUI 호출이 없다. 아래 항목은 설정을 바꿨거나 다른 노드를 쓸 때만 점검한다.
  - 타이머 주기가 `0.1` 이하(예: `0.2` s = 5 Hz)라면 `1.0 / 20.0`(20 Hz) 또는 `1.0 / 30.0`(30 Hz)으로 변경한다.
  - 디버그용 `cv2.imshow(...)` / `cv2.waitKey(...)` 호출이 있다면 주석 처리한다.
  - `--symlink-install`로 빌드된 상태라도 파일 추가·구조 변경 시 `cd ~/termproject_ws && colcon build --symlink-install --packages-select termproject_hw`로 재반영한다.

### 2.2 웹캠 자동 노출 가변 FPS 해제 (가장 흔한 원인)
```bash
# 자동 노출로 인한 프레임률 저하 차단
v4l2-ctl -d /dev/video0 -c exposure_dynamic_framerate=0

# 위 명령만으로 FPS가 안 오르면 수동 노출로 고정 (노출값은 현장 밝기에 맞춰 80~250 조정)
# v4l2-ctl -d /dev/video0 -c auto_exposure=1
# v4l2-ctl -d /dev/video0 -c exposure_time_absolute=150
```
> **주의**: 수동 노출로 화면 밝기가 크게 바뀌면 `real.yaml`의 `detector.hsv_ranges`가 달라질 수 있으므로, 변경 후 `/cube_debug`에서 주황 큐브 검출이 정상 유지되는지 반드시 확인한다.

### 2.3 OpenCV `YUYV` → `MJPG` 전환 + 내부 버퍼 1장 고정 + USB 분리
Linux OpenCV의 기본 `VideoCapture(idx)`는 비압축 `YUYV`를 열어 대역폭을 포화시키고, 내부 링 버퍼(기본 4장)가 쌓여 0.5~1.0초 지연을 유발한다. **`termproject_hw/top_camera_publisher` 에는 아래 설정이 이미 기본 적용되어 있다** (`config/camera.yaml`: `fourcc: MJPG`, `buffer_size: 1`; 캡처 해상도는 기존 호모그래피와 같은 기하를 위해 `1920x1080 → 640x480` 유지). 다른 카메라 노드를 쓸 때의 참고 코드:

```python
cap = cv2.VideoCapture(device_idx, cv2.CAP_V4L2)
cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
cap.set(cv2.CAP_PROP_FPS, 30)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
```
- **물리 배선**: 천장 카메라와 로봇팔 USB 시리얼(`ttyACM0`)은 허브를 거치지 말고 Jetson 본체의 **서로 다른 USB 포트에 직결**한다.

### 2.4 Jetson 전력 모드 `MAXN` 고정 및 불필요 프로세스 종료
```bash
# 보드별 MAXN 모드 번호 확인 후 전환 (보통 0번)
sudo nvpmodel -q
sudo nvpmodel -m 0
sudo jetson_clocks
```
- Jetson에서 실행 중인 불필요한 노드(`yolo_object_detector`), 브라우저, `rqt_image_view`를 모두 종료한다.

### 2.5 (복합 병목 시) `cube_detector.py`를 Jetson 로컬에서 실행
Jetson 로컬 `/top_cam`이 15~30 Hz로 회복되었는데도 PC 수신이 느리다면, 비압축 영상(`~28 MB/s`) 대신 경량 토픽 `/cube_obs`(float 5개, `~1.2 KB/s`)만 PC로 보내도록 `cube_detector.py`를 Jetson에서 실행한다.

- **호환성 근거**:
  - `cube_detector.py`·`vision.py`는 `numpy`, `cv2`, `yaml`, `rclpy`, `cv_bridge`만 필요하며(PyTorch/MuJoCo 불필요), Jetson 시스템 Python(`source ~/termproject_ws/jetson_env.sh` 후)에서 바로 실행 가능하다.
  - `policy_runner.py:264-268`은 `on_cube()`에서 PC 로컬 `time.monotonic()`을 쓰므로 Jetson↔PC 시각 차(Clock Skew) 문제가 발생하지 않는다.
- **반드시 지킬 3가지 주의사항**:
  1. **`/cube_debug` 주의 (`cube_detector.py:146-149`)**: 매 2프레임마다 비압축 이미지를 발행하므로, 본 실험 시 PC에서 `rqt_image_view /cube_debug`를 반드시 닫고 가능하면 코드에 `if self.dbg.get_subscription_count() > 0:` 가드를 추가한다.
  2. **실행 디렉터리 고정 (`cube_detector.py:123`)**: `homography: real/config/homography.yaml`을 상대경로로 읽으므로 반드시 `cd ~/termproject`에서 실행한다.
  3. **설정 동기화**: `real.yaml`의 `detector:` 섹션(HSV, `xy_offset_m`)이나 `homography.yaml`을 수정할 때마다 PC↔Jetson 간 `scp`로 동기화한다.

### 2.6 (최후 캡처 옵션) 해상도 `640×480 → 320×240` 축소 시 연동 수정표
`MJPG` 적용 후에도 Jetson CPU가 감당하지 못해 해상도를 절반(`320×240`)으로 내려야 하는 경우, **픽셀 좌표계 전체가 1/2로 축소**되므로 아래 항목을 **모두 함께** 수정해야 한다.

| 대상 파일 | 항목 | `640×480` 기준 | `320×240` 변환 |
|---|---|---|---|
| `real/config/homography.yaml` | `H` | 기존 3×3 행렬 | **재보정 권장** (또는 `H_320 = H_640 @ np.diag([2.0, 2.0, 1.0])`) |
| `real/config/homography.yaml` | `image_size` | `[640, 480]` | `[320, 240]` |
| `real/config/real.yaml` | `detector.roi_px` | `[150, 60, 460, 420]` | `[75, 30, 230, 210]` |
| `real/config/real.yaml` | `detector.min_area_px` | `260` | `65` (면적 1/4) |
| `real/config/real.yaml` | `detector.max_area_px` | `3000` | `750` (면적 1/4) |

> **권장**: 호모그래피 정밀도 저하와 재작업 부담을 피하려면 가능한 한 `640×480 + MJPG`로 해결하는 것이 우선이다.

---

## 3. 3단계: 그래도 Jetson에서 2~5 Hz일 때 — 저주파 안전 운용 설계

2단계 조치 후에도 카메라가 **2~5 Hz(프레임 간격 0.2~0.5 s)**에 머문다면, `cube_timeout_s`만 단순히 늘려서는 안 된다. 현재 코드 구조상 아래 **3가지 연쇄 버그**가 발생하므로 함께 보정해야 한다.

### 3.1 저주파 환경에서 발생하는 코드상 3가지 함정과 해법

#### 함정 ① [치명] 파지·운반 중 `_grasp_offset`이 뒤로 최대 20 mm 끌려가는 현상
- **원인 경로**:
  1. `policy_runner.py:117-126`의 `freeze_vision`은 `and not self.core.grip_closed_cmd` 조건이 걸려 있어 **그리퍼 닫힘 명령이 나오는 순간 비전 동결이 해제**된다.
  2. `policy_runner.py:362-363`은 `now - self.cube_time <= cube_timeout_s` 동안 **마지막으로 수신한 옛 `self.cube`를 20 Hz 매 틱마다 반복 주입**한다.
  3. 파지 직후 팔이 목표 쪽으로 이동할 때 `observation.py:62-76`(`CubeEstimator.update`)이 `grasped=True` & `have=True`로 판단해 `off = meas_xy - grasp_point[:2]`를 계산한다.
  4. **지연된(또는 정지 시점의) `meas_xy`**에서 **이동 중인 `grasp_point[:2]`**를 빼므로 `_grasp_offset`이 이동 반대 방향으로 최대 `max_grasp_offset = 20 mm`까지 오염된다.
  5. 목표 영역(50×50 mm)의 중심 대비 여유는 최대 `12.5 mm`뿐이므로, 최대 `20 mm` 편향은 **목표 밖 오버슈트·배치 실패**로 직결된다.
- **해결 설계**:
  1. **파지 명령 중 지연 비전 차단**: 저주파/고지연 환경에서는 `self.core.grip_closed_cmd`가 `True`일 때 `cxy_eff, cyaw_eff = None, None`으로 차단하여, 파지 직전에 고정된 좌표 + 20 Hz FK(`grasp_point + _grasp_offset`)로만 운반한다.
  2. **중복 프레임 주입 제거 (One-shot 소비)**: `PolicyRunner.on_cube()`에서 새 메시지가 올 때마다 시퀀스 번호(`cube_seq += 1`)를 증가시키고, `tick()`에서는 **새 프레임이 도착한 틱에만 1회 `cxy, cyaw`를 전달**한다. (`CubeEstimator`는 비파지 중 `None`이 들어와도 직전 `self.xy, self.yaw`를 유지한다 — `observation.py:90-95`.)

#### 함정 ② `RecoveryWrapper`의 `WAIT_DETECT`가 복구 전 낡은 프레임으로 조기 통과함
- **원인 경로**:
  - `recovery.py:285-293`의 `WAIT_DETECT`는 "새 카메라 프레임 5장"이 아니라 **`cxy is not None`인 20 Hz 제어 틱 5회(`0.25 s`)**를 카운트한다.
  - `cube_timeout_s`를 `0.75~1.0 s`로 늘리면, `MOVE_READY` 복귀 전에 찍힌 낡은 프레임 1장만으로도 `fresh=True`가 0.5초(10틱) 이상 유지되어 **팔이 복귀한 뒤 새 영상을 한 장도 못 본 상태에서 밀린 큐브의 옛 좌표로 즉시 재시작**한다.
- **해결 설계**:
  - **코드 보강 시(권장)**: `WAIT_DETECT` 진입 시점 이후 **실제로 새로 도착한 유효 프레임이 2~3장** 들어왔을 때만 `_finish_wait_detect()`를 호출하도록 수정한다.
  - **코드 미수정 임시 운용 시**: `wait_visible_frames`를 `int(cube_timeout_s * 20) + 6` 이상으로 올려, 이전 프레임의 타임아웃이 지나고 최소 1장 이상의 새 프레임이 도착해야 통과하도록 강제한다.

#### 함정 ③ `CubeTrackFilter`의 프레임 기반 필터가 2~5 Hz에서 시간상 5~15배 둔해짐
- **원인 경로 (`cube_detector.py:24-104`, `real.yaml:28-30`)**:
  - `max_jump_reset_frames: 4`: 30 Hz에서는 `0.13 s`지만 **2 Hz에서는 `2.0 s`** 동안 밀린 큐브 위치를 `"jump"`로 거부한다.
  - `smoothing_alpha: 0.6`: EMA 90% 수렴에 ~3프레임이 걸리므로 **2 Hz에서는 `1.5 s`**의 추가 추적 지연이 붙는다.
- **해결 설계**:
  - 정지 큐브 초기 위치를 1~2프레임 만에 수렴시키고 트랙 리셋 지연을 줄이도록 `smoothing_alpha`를 `0.85~1.0`으로 높이고 `max_jump_reset_frames`를 `2`로 낮춘다.

---

### 3.2 저주파(5 Hz / 2 Hz)용 `real.yaml` 권장 파라미터표

| 섹션 · 키 | 기본값 (20~30 Hz) | 5 Hz 권장값 | 2 Hz 권장값 | 조정 목적 |
|---|---:|---:|---:|---|
| `detector.smoothing_alpha` | `0.6` | `0.85` | `0.95` (또는 `1.0`) | 정지 큐브 초기 수렴 지연 제거 |
| `detector.max_jump_reset_frames` | `4` | `2` | `2` | 밀림 후 트랙 리셋 대기 시간 단축 (`2.0 s → 1.0 s`) |
| `runner.cube_timeout_s` | `0.25` | `0.40` | `0.75` | `프레임 주기 × 1.5~2배` (`/pickplace/start` 실패 방지) |
| `runner.freeze_vision_dist_m` | `0.045` | `0.050` | `0.055` | 지연된 부분 가림 프레임 유입 전 조기 고정 |
| `runner.wait_visible_frames` *(임시/코드 미수정)* | `5` | `14` | `21` | `cube_timeout_s * 20 + 6` (구프레임 조기 통과 방지) |
| `runner.wait_visible_frames` *(신규 프레임 카운트 수정 시)* | `5` | `2` | `2` | 복구 후 실제 신규 유효 프레임 2장 확인 |

---

### 3.3 저주파 모드 적용 후 현장 검증 체크리스트

본 평가 전에 고정 위치 `(0.300, 0.000, 0°)`에서 2~3회 시험 실행한 뒤 `tools/inspect_real_trial.py`로 아래 4가지를 확인한다.

- [ ] `/pickplace/start` 호출 시 `no fresh /cube_obs` 거부 없이 즉시 시작되는가?
- [ ] CSV 로그에서 `grasped_est == 1` 구간 동안 `est_x`, `est_y`가 그리퍼 이동과 일관되게 따라가며 뒤로 15~20 mm 끌려가지 않는가?
- [ ] `vision_frozen == 1` 진입 직전 `cube_x`, `cube_y`가 부분 가림으로 튀지 않았는가? (튀면 `freeze_vision_dist_m`을 `0.055 → 0.060`으로 소폭 상향)
- [ ] 인위적으로 빈 닫힘/복구를 1회 유발했을 때 `WAIT_DETECT`가 `MOVE_READY` 완료 후 **새 프레임**을 기다렸다가 갱신된 큐브 좌표로 재접근하는가?

---

## 4. 4단계: 그리퍼 카메라(`front_view`) 전환 의사결정 기준선

모든 저속 대응을 시도한 뒤 아래 기준으로 전환 여부를 결정한다.

| 최종 실측 상태 (`/top_cam`) | 결정 | 실행 전략 |
|---|---|---|
| **10~30 Hz** 회복 | **천장 카메라 유지** | 기존 `main` (`A_sym_v8`, 기본 `real.yaml`) 그대로 진행 |
| **2~5 Hz** & 지연 `< 0.5 s` | **천장 카메라 + 저주파 모드 유지** | 3절의 코드·파라미터 보정 적용 후 `A_sym_v8` 그대로 진행 (재학습 불필요) |
| **`< 1 Hz`** 또는 **2~3초 이상 프리징** | **그리퍼 카메라 브랜치(`feat/wrist-cam`) 전환** | 아래 **전환 우선순위**대로 진행 (`main` 보존) |

### 불가피하게 `feat/wrist-cam` 브랜치로 전환할 때의 권장 순서
1. **1순위 (재학습 없음 — 가장 현실적)**:
   - 팔이 항상 돌아가는 **고정 관찰 자세(`ready_pose` 또는 약간 더 높은 관찰 자세)**에서만 그리퍼 카메라로 큐브를 촬영한다.
   - 자세가 고정이므로 **천장 카메라와 동일하게 단일 평면 호모그래피 `H`**를 그대로 쓸 수 있고 Hand-Eye 캘리브레이션이 필요 없다.
   - 먼저 `ready_pose`에서 시작 영역 전체(`X[0.27, 0.33], Y[-0.06, 0.06]`)가 `front_view` 시야에 들어오는지 확인한 뒤, 초기 1회 측정 좌표를 `/cube_obs`로 넘겨 **기존 `A_sym_v8` 정책을 그대로 재사용**한다.
2. **2순위 (시야 부족 또는 이동 중 추적 필요 시)**:
   - 픽셀 입력 CNN-RL을 처음부터 학습하지 말고, 기존 **30~32차원 state 관측 구조를 유지**한 채 `env.py`에 `front_view`의 시야·가림·지연 모델만 추가해 기존 `A_sym_v8`에서 fine-tuning한다.
