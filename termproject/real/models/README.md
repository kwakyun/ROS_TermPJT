# real/models — 큐브 탐지 YOLO 가중치와 설치 (운영 절차: docs/37_최종실습_인수인계_1214.md)

| 파일 | 커밋 | 내용 |
|---|---|---|
| `cube_obb.pt` | O (최종만) | 실물 미세조정 YOLOv8n-OBB, 1클래스 `cube`. `real.yaml detector.model` 이 가리킨다 |
| `cube_obb_sim.pt` | O (중간) | 합성(D-sim) 사전학습 가중치 |
| `yolov8n-obb.pt` | X (gitignore) | ultralytics 사전학습 원본. 인터넷이 있으면 자동으로 받는다 |
| `offline_wheels/` | X (gitignore, 약 343 MB) | Python 3.10(실습 PC) 오프라인 설치 묶음 35개 |
| `requirements-yolo-py310.lock` | O | 묶음의 정확한 버전 목록 (uv 로 py3.10·manylinux_2_28 기준 해석) |

## 고정 버전
ultralytics 8.4.231, torch 2.9.1+cpu, torchvision 0.24.1+cpu, numpy 1.26.4, opencv-python 4.11.0.86.
numpy 는 1.x 로 고정한다(2.x 는 ROS cv_bridge·rclpy 확장과 충돌 위험, docs/37_최종실습_인수인계_1214.md 참조).

## 실습 PC (Ubuntu 22.04, ROS 2 Humble, venv `~/.venvs/termproject`)
인터넷이 되면:
```bash
source /opt/ros/humble/setup.bash && source ~/.venvs/termproject/bin/activate
pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cpu
pip install ultralytics==8.4.231 numpy==1.26.4 opencv-python==4.11.0.86
```
인터넷이 안 되면 `offline_wheels/` 와 `yolov8n-obb.pt` 를 USB 로 옮긴 뒤:
```bash
pip install --no-index --find-links real/models/offline_wheels -r real/models/requirements-yolo-py310.lock
```
설치 뒤 확인 (셋 다 통과해야 한다):
```bash
python3 -c "import ultralytics, numpy, torch, cv2; print(ultralytics.__version__, numpy.__version__, torch.__version__, cv2.__version__)"
#   → 8.4.231 1.26.4 2.9.1+cpu 4.11.0
python3 -c "import rclpy, cv_bridge; print('ros ok')"
python3 tests/test_detector.py
```

## 개발 WSL (`~/termproject/.venv`, Python 3.12)
```bash
P=~/termproject/.venv/bin/python
$P -m pip install torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cpu -c <(printf 'numpy==1.26.4\ntorch==2.9.1\nopencv-python==4.11.0.86\n')
$P -m pip install ultralytics==8.4.231 -c <(printf 'numpy==1.26.4\ntorch==2.9.1\nopencv-python==4.11.0.86\n')
```

## 오프라인 묶음 다시 만들기 (WSL, 인터넷 필요)
`pip download` 는 대상 파이썬 3.10 이 아니라 실행 파이썬 기준으로 의존성 조건을 평가해 3.11 전용 패키지를 끌어온다.
그래서 uv 로 3.10 기준 목록을 먼저 고정하고 `--no-deps` 로 받는다.
```bash
uv pip compile req.in --python-version 3.10 --python-platform x86_64-manylinux_2_28 \
  --extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match \
  --no-header --no-annotate -o real/models/requirements-yolo-py310.lock
F="--no-deps -d real/models/offline_wheels --python-version 3.10 --only-binary=:all: \
   --platform manylinux2014_x86_64 --platform manylinux_2_17_x86_64 --platform manylinux_2_28_x86_64"
grep -v +cpu real/models/requirements-yolo-py310.lock > /tmp/pypi.txt && pip download $F -r /tmp/pypi.txt
pip download $F --index-url https://download.pytorch.org/whl/cpu torch==2.9.1+cpu torchvision==0.24.1+cpu
```
검증(12/09): 네트워크 없이 새 Python 3.10.22 venv 에 이 묶음만으로 설치 → `import ultralytics` 와 `YOLO("yolov8n-obb.pt")`(task=obb) 통과.
