# 7조 임베디드 시스템 텀프로젝트 — SO-101 단일 큐브 Pick-and-Place

PPO 정책(`A_front_p25_h1/final`, 65° 가로 파지)과 `YOLOv8n-OBB`(`real/models/cube_obb.pt`)로 무작위 시작 배치(`X 0.270~0.330 m`, `Y ±0.060 m`, `yaw ±π`)의 25 mm 큐브를 집기 → 들어 올리기 → 운반 → 내려놓기 → 완전 해제 → `(0.390, 0.000)` 중심 50×50 mm 영역 안 2초 유지까지 수행한다.

운영 절차와 현재 후속 과제는 `../docs/`([`39_실습후속_진단인수인계_1214.md`](../docs/39_실습후속_진단인수인계_1214.md), [`38_실습결과_인수인계_1214.md`](../docs/38_실습결과_인수인계_1214.md), [`37_최종실습_인수인계_1214.md`](../docs/37_최종실습_인수인계_1214.md))를 본다.

## 폴더 구조

```text
termproject/
├── config/
│   ├── task.yaml                        공통 환경·판정·제어·학습 설정
│   ├── exp_A_front_p25_stage1.yaml      채택 정책 A_front_p25_h1 학습 설정 (65° front_tilt)
│   └── exp_A_front_v2_eval_nominal.yaml 공칭 평가·영상 녹화용 오버라이드 (DR 비활성)
├── models/                              로봇·작업판·큐브 MuJoCo 모델
├── pickplace/                           시뮬레이션·RL (ROS 불필요)
│   ├── env.py                           Gymnasium 환경 (시작 조건, 성공 판정, DR)
│   ├── geometry.py                      yaw 대칭 인코딩, 밑면 꼭짓점·영역 판정, SuccessTracker
│   ├── kinematics.py                    FK/IK (sim·real 공용, front_tilt 포함)
│   ├── controller.py                    Action→관절 목표, PolicyCore (sim·real 공용)
│   ├── observation.py                   관측 벡터·큐브 추정기 (sim·real 공용)
│   ├── reward.py                        단계형 보상
│   └── train.py / evaluate.py / record_video.py / compare.py / rl.py
├── real/                                실물 노드 (ROS 2 Humble)
│   ├── cube_detector.py                 /top_cam → /cube_obs (YOLOv8n-OBB 전용, HSV 런타임 폴백 금지)
│   ├── vision_yolo.py                   YoloCubeDetector (전처리 ROI·unsquash + 후처리)
│   ├── vision.py                        호모그래피 투영, 시차 보정(reproject_parallax), 오프라인 라벨 보조
│   ├── policy_runner.py                 /real/joint_states + /cube_obs → ref_model·S-curve·복귀 → /joint_targets
│   ├── recovery.py                      빈 닫힘 / 팔 정지 복구 상태 머신
│   ├── models/cube_obb.pt               동결 YOLOv8n-OBB 가중치
│   └── config/                          real.yaml, homography.yaml, occlusion_model.yaml, servo_fit.yaml, r1/*.yaml
├── jetson_ws/                           Jetson ROS 2 워크스페이스 (~/termproject_ws)
│   ├── jetson_env.sh / fastdds_lan.xml  Jetson 환경 및 Fast DDS LAN 프로파일
│   └── src/termproject_hw               arm_io (50 Hz), top_camera_publisher (20 Hz)
├── tools/                               정합·게이트·DoD 검증(verify_dod)·결함 시뮬(sim_faults)·배치·로그 진단 도구
├── tests/                               단위 시험 19모듈 (pytest 미사용: python3 -m tests.<모듈>)
├── reports/dod/                         단일 DoD 검증 기준선 스냅샷 (baseline_2295861.json)
├── pc_env.sh                            PC(WSL) 터미널 표준 환경 (ROS → venv → PYTHONPATH → DDS)
└── requirements.txt
```

## 빠른 실행 (WSL)

```bash
TEAM_ID=7 source <termproject 경로>/pc_env.sh
python3 -m tools.verify_dod --profile fast
python3 -m tools.check_runner_parity --run A_front_p25_h1
python3 -m tools.check_front_gate --run A_front_p25_h1 --which final
python3 -m pickplace.evaluate --run A_front_p25_h1 --which final --env-exp config/exp_A_front_v2_eval_nominal.yaml
MUJOCO_GL=glfw python3 -m pickplace.record_video --run A_front_p25_h1 --which final --env-exp config/exp_A_front_v2_eval_nominal.yaml --out videos/final_sim_10trials.mp4
python3 -m tools.make_submission_zip --out <submission.zip> --verify
python3 -m tools.verify_dod --profile deliverable --zip <submission.zip> --report <report.pdf>
```

## AI 활용 표기

환경·IK·판정·학습·실물 노드 코드의 초안은 AI 어시스턴트와 함께 작성했고,
팀이 실행·검증·수정한 내역은 보고서 '문제 해결' 절과 커밋 기록에 남긴다.
