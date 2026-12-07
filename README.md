# 7조 임베디드 시스템 텀프로젝트 — Advanced 단일 큐브 Pick-and-place

SO-101 로봇팔 + 천장 카메라 + RL(PPO) 정책으로 25 mm 큐브를 목표 영역 `(0.390, 0.000)` 에 옮겨 놓는다.

```text
.
├── termproject/   코드·설정·학습 결과 (PC 시뮬·실물 노드 + Jetson ROS 2 워크스페이스)
│   ├── pickplace/  real/  tools/  tests/  config/  models/  runs/  reports/  logs/
│   ├── jetson_ws/  Jetson 패키지 termproject_hw (arm_io, top_camera_publisher)
│   └── pc_env.sh   PC(WSL) 터미널 표준 환경
└── docs/          계획·개념·학습 보고서·실습 절차서
```

## 실물 실습 표준 절차
[`docs/20_2회차_실습_AZ_절차서.md`](docs/20_2회차_실습_AZ_절차서.md) 하나로 사전 준비(PC venv, Jetson 빌드)부터 본 평가까지 진행한다.

```bash
# PC (WSL Ubuntu 22.04 + ROS 2 Humble)
TEAM_ID=7 source termproject/pc_env.sh
# Jetson (termproject/jetson_ws 를 ~/termproject_ws 로 복사·빌드한 뒤)
TEAM_ID=7 source ~/termproject_ws/jetson_env.sh && ros2 run termproject_hw arm_io
```

코드 구조와 시뮬레이션 학습·평가 명령은 [`termproject/README.md`](termproject/README.md) 참조.
