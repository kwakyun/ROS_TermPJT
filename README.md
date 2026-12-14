# 7조 임베디드 시스템 텀프로젝트 — SO-101 단일 큐브 Pick-and-Place

SO-101 로봇팔 + 천장 카메라(`YOLOv8n-OBB`) + PPO 강화학습 정책(`A_front_p25_h1/final`)으로 25 mm 큐브를 목표 영역 `(0.390, 0.000)` 중심 50×50 mm 정사각형 안에 옮겨 놓고 완전히 해제한 뒤 2초 이상 유지한다.

## 확정 시스템 계약 (임의 변경·폴백 금지)

- **채택 정책**: `A_front_p25_h1` (`which: final`, `termproject/runs/A_front_p25_h1/policy_final.zip`)
- **65° 가로 파지 전용**: `approach: front_tilt`, `front_pitch_deg: 25.0`, `front_branch: 1` (`wrist_roll ≈ +90°`), `front_phi_max_deg: 0.0` (수직 접근 `down` 폴백 금지)
- **비전 파이프라인**: `YOLOv8n-OBB` (`termproject/real/models/cube_obb.pt`, `conf: 0.5`) 전용. OpenCV는 전처리(`roi_px`, `unsquash_x`)·후처리(`contourArea`, 호모그래피, 시차 보정)만 사용하며 OpenCV 단독/HSV 런타임 폴백 금지

```text
.
├── AGENTS.md        에이전트 실행 하네스·결합도 경계·검증 규칙
├── docs/            현역 인수인계·실측·과제 규정 (진입 목록: docs/00_문서안내.md)
└── termproject/     PC(WSL) 시뮬·실물 노드 + Jetson ROS 2 워크스페이스 (상세: termproject/README.md)
```

## 바로 읽을 문서

1. [`docs/39_실습후속_진단인수인계_1214.md`](docs/39_실습후속_진단인수인계_1214.md) — **현재 작업 첫 진입 문서** (기준 동결본 `2295861`, Trial 4 대각선 자세 Z 지연 진단, +X 놓기 오차, 다음 아토믹 루프 및 채택 관문)
2. [`docs/38_실습결과_인수인계_1214.md`](docs/38_실습결과_인수인계_1214.md) — 12/14 실물 4회 시험 기록(Trial 2 첫 성공), 동결본 반영 변경, 기각된 접근 R1–R5
3. [`docs/37_최종실습_인수인계_1214.md`](docs/37_최종실습_인수인계_1214.md) — **실습실 PC(WSL) ↔ Jetson SSH 운영 절차** (네트워크·DDS, 안전 수칙, 사전 점검·YOLO G5/G6·실행·`real.yaml` 현장 튜닝표)
4. [`docs/00_문서안내.md`](docs/00_문서안내.md) — 현역 문서 전체 목차 및 과거 Git 아카이브 안내

## 표준 환경 로드

```bash
# PC (WSL Ubuntu 22.04 + ROS 2 Humble)
TEAM_ID=7 source termproject/pc_env.sh
# Jetson (termproject/jetson_ws 는 커밋 9f844e4 배포 상태 유지)
TEAM_ID=7 source ~/termproject_ws/jetson_env.sh
```

코드 구조·테스트·DoD 검증(`python3 -m tools.verify_dod --profile fast`)·평가·영상 녹화 명령은 [`termproject/README.md`](termproject/README.md)를 참조한다.
