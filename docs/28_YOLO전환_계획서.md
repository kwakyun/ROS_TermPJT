# 28. 큐브 탐지 YOLO 전환 계획서 (인수인계용)

작성 2026-12-09. 기준 커밋 `3ccde6c`. 검사 **2026-12-21(월)**. 남은 실습일: 2주차(12/10~12/12 중 분반 배정일), 3주차(12/17~12/19 중 분반 배정일) — `TERM_PROJECT.pdf` §5.

---

## 0. 왜 바꾸는가 (규정)
- 조교 공지 (12/09): **초기 객체 탐지에 OpenCV 만 쓰는 방식은 불가.** YOLO 로 탐지하고 전처리·후처리에 OpenCV 를 함께 쓰는 것은 가능.
- 현재 실물 탐지 `termproject/real/vision.py::detect_cube` = HSV `inRange` → `findContours` → `minAreaRect`. **OpenCV 단독 탐지라 위반.** 저장소·venv 어디에도 YOLO 가 없다(ultralytics 미설치).
- 범위는 탐지 단계만이다. 정책(A_front_v2b), 러너, 복구, 시뮬 학습은 바꾸지 않는다.
- 시뮬 정책 관측은 시뮬레이터 상태(+ 추정기)를 쓴다. 공지가 시뮬에도 적용되는지는 조교 확인 대상(§9-1).

## 1. 목표와 통과 기준
| # | 항목 | 기준 | 측정 |
|---|---|---|---|
| G1 | 규정 | 실행 경로(`cube_detector`)의 탐지 = YOLO 만. HSV 는 실행 중 호출되지 않음(대체 경로 없음) | 코드 경로 시험 |
| G2 | 위치 정확도 | 실물 시험셋 중심 오차 중앙값 ≤ 2.5 mm, p95 ≤ 5 mm (현재 1 px ≈ 1.25 mm) | 라벨 대비 |
| G3 | yaw 정확도 | 오차 중앙값 ≤ 5°, p95 ≤ 10° (90° 대칭 접음 후) | 라벨 대비 |
| G4 | 검출률 | 가림 없는 프레임 재현율 ≥ 98 %, 오검출(작업판 밖·부품) ≤ 1 % | 실물 시험셋 |
| G5 | 가림 안전 | 손목 가림 프레임에서 **틀린 위치(> 10 mm)를 내보내지 않음** (놓침은 허용, 추정기가 처리) | 가림 시험셋 |
| G6 | 지연 | 실습 PC 추론 프레임당 ≤ 50 ms (p95), `/cube_obs` 주기 ≥ 15 Hz | 실측 |
| G7 | 회귀 | test_detector·test_estimator·test_adapter·test_runner_front·test_recovery 통과, 러너 parity 0 | 시험 |
| G8 | 시스템 | 실물 회차에서 HSV 시절 대비 파지 단계 도달률이 같거나 높음 | 실습 3주차 |

## 2. 설계 — 바꾸는 곳은 한 곳
현재 책임 분리(측정 → 추정 → 제어 → 복구)를 그대로 쓴다. 교체 지점(seam)은 **픽셀에서 큐브 4꼭짓점을 얻는 부분**이다.

```
/top_cam (640x480, Jetson 이 1920x1080 을 비등방 축소)
  └─ [전처리, OpenCV] ROI [150,60,460,420] 자르기 → 입력 크기 맞춤
       └─ [탐지, YOLO] YOLOv8n-OBB: 큐브 1 클래스, 회전 박스 4꼭짓점 + 신뢰도
            └─ [후처리, OpenCV·numpy] ROI 좌표 복원 → pixels_to_base(H) → parallax_correct → 중심·yaw 접기
                 └─ CubeDetection(xy, yaw, pixel, area_px, corners_px)   ← 기존 형식 그대로
                      └─ CubeTrackFilter → /cube_obs → 추정기 → 러너 (변경 없음)
```

- **회전 박스(OBB)**: 4꼭짓점이 바로 나와 기존 후처리(호모그래피·시차·yaw 접기)를 재사용한다. 영상 비등방 축소로 큐브가 직사각형(가로세로비 ~1.33)으로 보여도 꼭짓점을 호모그래피가 바로잡는다.
- **yaw 정밀도 대안(조건부)**: YOLO 박스 안에서만 OpenCV 로 모서리를 다듬는 후처리. 해석 확인(§9-2) 후에만 쓴다. v2b 는 앞 접근 roll 고정(`front_phi_max_deg 0`)이라 위에서 잡는 방식보다 yaw 의존이 작다.
- **신뢰도와 가림**: 임계값 미만은 미검출로 내보내고, 기존 추정기 가림 처리(`freeze_vision_dist_m`, resight guard)와 필터(`workspace_xy`, `max_jump_m`)가 맡는다.
- **파일 구성 (목표 상태)**
  - `termproject/real/vision.py`: 호모그래피·시차·yaw 계산을 `corners_to_detection(corners_px, area_px, cfg, calib) -> CubeDetection` 으로 분리(두 탐지기 공유, 중복 금지). HSV 함수는 `detect_cube_hsv` 로 이름을 바꿔 **오프라인 분석·라벨 전용**임을 명시.
  - `termproject/real/vision_yolo.py` (신규, ROS 비의존): `YoloCubeDetector(cfg).detect(bgr, calib) -> (Optional[CubeDetection], debug)`. ultralytics 는 이 파일에서만 import. 시험용으로 모델 대신 꼭짓점을 돌려주는 주입 함수를 받을 수 있게 한다.
  - `termproject/real/cube_detector.py`: `detect_cube` 호출(현재 134행)을 `YoloCubeDetector.detect` 로 교체. 디버그 영상에 신뢰도 표시.
  - `termproject/real/config/real.yaml` `detector:`: `model`, `imgsz`, `conf`, `iou` 추가. 기존 필터 키(`roi_px`, `workspace_xy`, `max_jump_m` 등) 유지. HSV 키(`hsv_ranges`, `min_area_px` …)는 `label_assist:` 블록으로 이동.
  - `detect_cube` 기존 호출처(이름 변경 시 함께 갱신): `tools/check_vision_sim.py`, `tools/eval_horizontal_grasp.py`, `tools/occlusion_replay.py`, `real/tune_hsv.py`(라벨 도구로 전환).
- **추론 장치**: 실습 PC CPU. Jetson 은 서보 제어 전용(제어 주기 결합 방지).

## 3. 데이터
| 출처 | 양 | 라벨 | 용도 |
|---|---|---|---|
| D-sim: MuJoCo `top_view` 렌더(`tools/check_vision_sim.py` 카메라 모델 재사용), 큐브 색·조명·노이즈·블러·팔 자세 무작위 | 2,000~5,000 | 시뮬 상태 꼭짓점 투영(자동) | 파이프라인 구축·사전 학습. 실물 카메라와 달라 **단독 사용 금지** |
| D-real: 실습 2주차 `/top_cam` 프레임 | 400~600 (시작 범위·목표 영역·운반 중·손목 가림·빈 판 50) | HSV 라벨 도구 초안 → 사람이 전수 확인 | 미세조정·검증 (학습 70 / 검증 15 / 시험 15, **회차 단위 분할**) |
| D-aug: 실물 빈 판 배경 + 실물 큐브 잘라 붙이기 | 1,000 | 붙인 위치 | 위치·yaw 다양화 |

- 큐브 색 = 조 배정색 1개(현재 주황, `real.yaml` hsv 주석). 빨강 케이블·부품이 보이는 프레임을 음성 예로 넣는다.
- 경로: 이미지 `termproject/logs/yolo/` (gitignore 추가), 최종 가중치만 `termproject/real/models/cube_obb.pt` 로 커밋(제출 소스 포함).

## 4. 학습
- `termproject/tools/train_yolo.py`: ultralytics `yolov8n-obb.pt` 에서 시작, imgsz 384(ROI 310x360), epoch 80~150, CPU. D-sim 사전 학습 → D-real + D-aug 미세조정.
- `termproject/tools/eval_yolo_cube.py`: §1 G2~G5 를 라벨 대비로 계산(같은 프레임의 HSV 결과도 함께 → Before/After 표).
- 재현성: 시드, 데이터 목록 파일, ultralytics 버전을 `termproject/requirements.txt` 에 고정.

## 5. 검증 (Before vs After)
| 단계 | 방법 | 비교 대상 |
|---|---|---|
| V1 오프라인 | D-real 시험셋 G2~G5 | 같은 프레임 HSV (Before) |
| V2 지연 | 실습 PC `cube_detector` 실측 p50/p95 (CPU 부하 포함) | G6 |
| V3 시뮬 정합 | `check_vision_sim` 에 YOLO 경로 추가, 위치·yaw 오차 | HSV 시뮬 결과 |
| V4 관측 잡음 내성 | V1 실측 오차 분포를 `tools/sim_faults.py` 카메라 결함에 넣어 v2b 러너 경로 ideal/occ_real | 현재 occ_real 8/10 |
| V5 실물 | 실습 3주차: 고정 배치 정지 관측(`real/record_obs.py` → `tools/analyze_obs_eval.py`) → 회차 | 2회차(12/07) HSV 관측 수치 |

## 6. 결합도 점검 (AGENTS.md §4)
- 경계 B(비전 ↔ 제어): `CubeDetection` 형식과 `/cube_obs` 메시지 불변 → 추정기·러너·복구 무변경.
- 단일 출처: 호모그래피·시차·yaw 접기 = `corners_to_detection` 하나. ROI·작업판 범위 = `real.yaml` 하나.
- 중복 제거: 실행 경로에 HSV 대체 경로를 남기지 않는다(규정 위험 + 이중 경로).
- 환경: ultralytics 설치가 numpy 를 2.x 로 올리면 ROS cv_bridge 가 깨질 수 있다 → `numpy<2` 고정, 설치 직후 `rclpy`·`cv_bridge` import 와 test_detector 실행.

---

## 7. 작업 순서 (위상정렬)

### 7.1 의존 그래프
```
L0 (병렬 4)                L1 (병렬 2)              L2            L3 실습 2주차 (사람)        L4 (순차, 일부 병렬)            L5 실습 3주차      L6
┌ Y1 실행 경로·인터페이스 ─┬──────────────> Y7 라벨·평가 도구 ─┐
│                          └─┐                                  │
├ Y2 합성 데이터 생성기 ─────┼──> Y4 합성 학습 + V3 ───────────┼─> R0 리허설 ─> M1 환경 확인 ─> M2 프레임 수집 ─> Y5a 라벨 확인 ─> Y5b 미세조정 ─┬─> Y5c V1 ─┐
├ Y6 환경·의존성 ────────────┘                                  │                ‖ (같은 날 서보 D1~D6)            ├─> Y5d V2 ─┼─> V5 실물·설정 동결 ─> 12/21 검사
└ Y3 프레임 수집 도구·절차 ─────────────────────────────────────┘                └─> M3 즉석 확인(합성 모델)        └─> Y5e V4 ─┘
```

### 7.2 노드 표
| 단계 | ID | 작업 | 선행 | 소유 파일 (동시 작업 시 이 파일만 수정) | 완료 기준 (증거) |
|---|---|---|---|---|---|
| **L0** | **Y1** | §2 파일 구성대로 실행 경로 분리. `corners_to_detection` 분리, `vision_yolo.py`, `cube_detector` 교체, `detect_cube_hsv` 이름 변경과 호출처 갱신, `real.yaml` detector 블록. 모델 없이 꼭짓점 주입으로 시험 | — | `real/vision.py`, `real/vision_yolo.py`, `real/cube_detector.py`, `real/config/real.yaml`(detector 블록만), `real/tune_hsv.py`, `tools/check_vision_sim.py`, `tools/eval_horizontal_grasp.py`, `tools/occlusion_replay.py`, `tests/test_detector.py`, `tests/test_vision_yolo.py`(신규) | HSV 결과를 꼭짓점 주입으로 넣었을 때 기존 `detect_cube` 와 xy·yaw 비트 동일. `cube_detector` 가 HSV 를 import 하지 않음(G1 시험). §5.1 회귀 시험 통과 |
| | **Y2** | 합성 데이터 생성기: `top_view` 렌더, 무작위화, YOLO-OBB 라벨(정규화 4꼭짓점), ROI 자르기 반영 | — | `tools/yolo_sim_data.py`(신규), `logs/yolo/sim/`(생성물) | 샘플 50장 라벨 겹침 이미지, 투영 오차 < 1 px |
| | **Y3** | 프레임 수집 도구: `/top_cam` png 저장 + 같은 시각 `/real/joint_states` CSV. 수집 목록(위치·yaw·가림·빈 판)과 절차(약 15분)를 docs/25 에 추가 | — | `real/lab/capture_frames.py`(신규), `real/lab/README.md`, `docs/25_앞접근_실습절차서.md` | 오프라인 자체 시험(가짜 발행자), 저장 형식 문서화 |
| | **Y6** | 환경: sim venv(`~/termproject/.venv`)에 ultralytics 설치, `numpy<2` 고정, `requirements.txt` 갱신. 실습 PC(ROS Humble venv) 설치 절차 작성 | — | `termproject/requirements.txt`, `termproject/real/models/README.md`(신규), `.gitignore`(`termproject/logs/yolo/`) | `import ultralytics, numpy` 버전 출력, numpy 1.x 유지, 회귀 시험 통과 |
| **L1** | **Y4** | 합성 데이터로 학습 + V3 | Y1, Y2, Y6 | `tools/train_yolo.py`(신규), `real/models/cube_obb_sim.pt` | 시뮬 위치 오차 중앙값 ≤ 2.5 mm, 지연 개발 PC 측정값 |
| | **Y7** | 라벨 도구(HSV 초안 → YOLO-OBB txt + 확인용 겹침 이미지)와 평가 도구(G2~G5, HSV Before 동시 계산) | Y1 | `tools/yolo_label_assist.py`(신규), `tools/eval_yolo_cube.py`(신규) | 12/07 로그 대신 D-sim 으로 시연, 지표 표 출력 |
| **L2** | **R0** | 리허설: D-sim 프레임을 가짜 `/top_cam` 으로 재생해 `cube_detector`(YOLO) → `/cube_obs` 확인, 수집 도구 건조 실행, 실습 당일 명령 목록 확정 | Y1, Y3, Y4, Y6, Y7 | (코드 변경 없음, 결과는 이 문서 §11.5 에 기록) | 전 과정 1회 통과 |
| **L3** | **M1** | 실습 PC 환경 확인: ultralytics 설치·`rclpy`/`cv_bridge` import·지연 1분 측정 | R0 | — | G6 1차 측정 |
| | **M2** | 프레임 수집 400~600장. **서보 측정 D1~D6 과 병렬 가능**(카메라와 팔은 독립, 팔이 움직이는 프레임이 가림 데이터가 됨) | M1 | `logs/yolo/real/<날짜>/` | 수집 목록 충족 |
| | **M3** | 합성 모델로 즉석 실물 확인(정지 큐브 5배치, 기록만) | M1 | — | 오차 기록(미세조정 전 기준선) |
| **L4** | **Y5a** | 라벨 확인: 라벨 도구 초안 → 사람이 전수 확인·수정 | M2, Y7 | `logs/yolo/real/` 라벨 | 시험셋 라벨 100 % 사람 확인 |
| | **Y5b** | 미세조정 (D-real + D-aug) | Y5a | `real/models/cube_obb.pt` | 검증셋 지표 |
| | **Y5c** | V1 (G2~G5, HSV Before 와 같은 프레임) | Y5b | 결과 `termproject/reports/yolo/` | G2~G5 |
| | **Y5d** | V2 지연(가능하면 실습 PC 원격, 아니면 개발 PC + 보정) | Y5b | 〃 | G6 |
| | **Y5e** | V4 실측 오차를 넣은 v2b 러너 경로 시뮬 | Y5c | 〃 | occ_real ≥ 8/10 유지 |
| **L5** | **V5** | 실습 3주차: 정지 관측 → 회차. 미달이면 그날 프레임 추가 수집 → Y5b 재실행(약 20분). 최종 가중치·설정 동결, 커밋(사용자 승인) | Y5c, Y5d, Y5e | — | G8, 12/21 설정 동결 |

### 7.3 병렬 처리 규칙
- **L0 네 작업(Y1·Y2·Y3·Y6)은 소유 파일이 겹치지 않아 동시 진행 가능.** L1 의 Y4·Y7 도 동시 진행 가능(Y4 = CPU 학습, Y7 = 코드).
- **Y5c·Y5d 는 병렬**, Y5e 는 Y5c 의 오차 분포가 필요해 뒤에 온다.
- **실습일(L3)**: M2 프레임 수집과 서보 측정 D1~D6(docs/25 §7) 은 같은 시간에 진행한다. 팔은 한 대라 서보 측정 순서는 순차.
- **CPU·메모리**: 개발 WSL 14 코어 / 메모리 약 11 GB. YOLO 학습은 한 번에 하나, 학습 중 대규모 시뮬(`eval_faults --workers 4`)을 함께 돌리지 않는다.
- **임계 경로**: Y2 → Y4 → R0 → M2(실습 2주차) → Y5a → Y5b → Y5c → Y5e → V5(실습 3주차). **실습 2주차 전에 R0 까지 끝내는 것**이 일정의 핵심이다.

## 8. 위험과 대응
| 위험 | 영향 | 대응 |
|---|---|---|
| 큐브가 작음(약 20×20 px, 면적 370~480 px) | 위치·yaw 오차 | ROI 자르기 + imgsz 384. 부족하면 1920x1080 원본 ROI 자르기(Jetson 발행 해상도 변경은 마지막 수단) |
| 실물 데이터가 2주차 하루뿐 | 일반화 | 수집 목록을 미리 정하고 잘라 붙이기 증강 |
| 3주차 조명·카메라 변화 | 검출률 하락 | 3주차 첫 10분 정지 관측 → 미달 시 추가 수집·재학습(약 20분) |
| 손목 가림 오검출 | 잘못된 파지 | 신뢰도 임계값 + 면적 하한, 가림 프레임 학습, G5 |
| 추론 지연 | 오래된 프레임 | 실측 후 imgsz 320 또는 ONNX 내보내기 |
| numpy 2.x 승격 | ROS cv_bridge 깨짐 | `numpy<2` 고정, Y6·M1 에서 import 확인 |
| 규정 해석(후처리 범위, 시뮬 적용) | 감점 | §9 를 조교에게 확인, 보고서에 근거 |

## 9. 결정이 필요한 것 (사용자·조교)
1. 공지가 시뮬 관측에도 적용되는지(조교). 적용되면 시뮬 평가·영상에 렌더 + YOLO 관측 경로 추가(Y2 재사용).
2. YOLO 박스 안 OpenCV 모서리 보정을 후처리로 인정하는지(조교). 기본안은 OBB 단독.
3. 실습 2주차·3주차 날짜(분반).

## 10. 보고서 반영
- 설계 적절성(관측): 탐지(YOLO-OBB) → 좌표 변환(호모그래피·시차) → 추적 필터 → 추정기, OpenCV 의 역할(전처리·후처리) 구분.
- 비교실험 후보: HSV(Before) vs YOLO(After) — 같은 프레임 위치·yaw 오차·검출률·지연, 그리고 그 오차를 넣은 시뮬 성공률.

---

## 11. 인수인계

### 11.1 지금 상태 (2026-12-10 새벽, 실습 2주차 당일)
- 마지막 커밋 `30c6cfa`. 아래 YOLO 작업은 커밋 전(사용자 승인 대기).
- **YOLO 전환**: L0(Y1·Y2·Y3·Y6) 완료, L1 도구(Y7 라벨·평가, Y4 학습 스크립트) 완료. 합성 모델 학습(Y4) 진행 기록은 §11.5. R0(가짜 `/top_cam` 으로 `cube_detector` 관통)은 미실시.
- **실행 경로는 이제 YOLO 전용이다.** `cube_detector` 는 `detector.model` 가중치가 없으면 시작하지 않는다(HSV 대체 경로 없음). 실습에서는 수집 → 라벨 → 미세조정을 정책 회차보다 먼저 한다(docs/25 §8).
- 사용자 원칙(12/09): 성능 우선, 단 과제 규정·조교 공지와 충돌하면 규정 우선. 해석이 애매하면(§9-1, §9-2) 조교 확인 전까지는 불허로 본다. YOLO 박스 안 OpenCV 모서리 보정은 구현하지 않았다.
- **정책**: 사용자는 **A_front_v2b** 에 집중하기로 했다. 명목 공식 10/10, 110 회 106/110, 시뮬 영상 `termproject/videos/A_front_v2b_best_10trials.mp4` (gitignore). 단 `termproject/real/config/real.yaml` 의 `runner.run` 은 **아직 `A_sym_horiz_p90` (final)** 이다. v2b 전환(`run: A_front_v2b_view`, `which: best`)은 사용자 승인 대기.
- **서보 정합 트랙(docs/26 W13)**: 실습 측정 묶음(D4·D1·D2·D5·D6, 약 27분, `termproject/real/lab/`)과 현장 판정 스크립트(`tools/lab_decide.py`) 준비 완료. 실물 지배 결함은 pan·wrist_flex 미측정 띠. Jetson band 보상은 실측·공중 점검(`reports/band_comp/SAFETY.md`) 통과 전에는 켜지 않는다. 실물 기본안은 p90 + 보상 끔, v2b 는 조건부 1순위(`reports/w13_sim/README.md`).
- 12/08 서보 모델 τ 는 계단 도구 큐 적체로 부풀었다(도구 수정 완료, 12/09 이전 계단 로그는 적체 포함). 보정 모델 `reports/band_comp/refit_1207/steppd_0.18/servo_fit.yaml`.

### 11.2 반드시 읽을 문서 (순서대로)
0. **12/10 실습일이면 `docs/29_실습인수인계_YOLO_1210.md` 부터 읽는다**(당일 순서·명령·판정 기준이 한 문서에 있다).
1. `AGENTS.md` (저장소 루트) — 행동 규칙: 근본 해결 우선, 단일 출처·단일 소유자, 실측 없는 주장 금지, **사용자 요청 없이 commit/push 금지**.
2. `docs/TERM_PROJECT.pdf` — 과제 규정(텍스트 추출이 필요하면 pypdf). 특히 §1.3 성공 조건, §1.4 영상·실물 규정, §2.2 실물 채점, §3 제출물.
3. **이 문서 (`docs/28`)** — §0·§2·§7·§11.
4. `docs/25_앞접근_실습절차서.md` §0(기동·환경)·§7(실습 측정) — 실습일 절차, Y3 가 수집 절차를 여기에 넣는다.
5. `docs/26_다음단계_서보모델정합_계획서.md` §5·§10 — 서보 트랙 상태와 실습일 DAG(같은 날 병행).
6. `docs/27_실물실험_실측기록.md` §1(카메라·하드웨어 실측), §3(2회차 HSV 관측 수치 = YOLO Before 기준).
7. 코드: `termproject/real/vision.py`, `termproject/real/cube_detector.py`, `termproject/real/config/real.yaml`(`detector:` 블록), `termproject/tools/check_vision_sim.py`, `termproject/tests/test_detector.py`.
8. 참고(필요 시): `termproject/reports/w13_sim/README.md`(v2b 후보 평가), `termproject/reports/band_comp/README.md`·`refit_1207/README.md`(서보 결과).

### 11.3 실행 환경
- 개발 머신: Windows + WSL. 저장소 WSL 경로 `/mnt/c/WorkSpace/ROS_TermPJT/termproject`.
- 시뮬·시험: `cd /mnt/c/WorkSpace/ROS_TermPJT/termproject && export PYTHONPATH=$PWD OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MUJOCO_GL=glfw`, 파이썬 `~/termproject/.venv/bin/python` (numpy 1.26.4, torch 2.9.1 CPU, opencv 4.11). pytest 없음 → `python tests/<name>.py` 직접 실행.
- 개발 WSL 의 ROS 는 **jazzy**, 실습 PC 는 `termproject/pc_env.sh` 기준 **Humble + `~/.venvs/termproject`**(개발 WSL 에는 이 venv 없음). Y6 는 두 환경 모두의 설치 절차를 남긴다.
- 회귀 시험 묶음: `tests/test_arm_io.py test_adapter.py test_runner_front.py test_recovery.py test_detector.py test_estimator.py test_success_rules.py test_make_band_comp.py test_servo_model.py test_vision_yolo.py`. YOLO 도구 셀프테스트: `python -m tools.yolo_data`, `python real/lab/capture_frames.py --selftest`.
- R0 리허설(개발 WSL): jazzy 에 cv_bridge 가 없어 시험용 대체 모듈을 PYTHONPATH 에 넣고, `capture_frames.py fake-pub` → `cube_detector.py --model ...` → `/cube_obs` 발행을 확인했다(12/10, 약 10 Hz, 생성 작업과 CPU 공유). 큰 영상은 `FASTDDS_BUILTIN_TRANSPORTS=LARGE_DATA` 가 있어야 3.5 Hz 이상 나온다(개발 PC 한정). 셀프테스트: `python -m tools.calibrate_fk_offset --selftest`, `tools.lab_occlusion_map`, `tools.servo_step_test`, `tools.gripper_timing`, `tools.servo_identify`.
- 메모리: WSL 약 11 GB. 시뮬 평가는 `--workers 4` 이하, 학습은 한 번에 하나.
- 위생: 커밋 파일에 개인 사용자명·홈 절대경로 금지(`~/` 사용). `videos/*.mp4`, `logs/yolo/` 는 커밋하지 않는다.

### 11.4 주의할 점
- `/top_cam` 은 1920x1080 → 640x480 **비등방 축소** 영상이다. 정사각형 큐브가 화면에서 가로세로비 ~1.33~1.5 로 보인다. 라벨·증강에서 정사각형을 가정하지 말 것.
- `real.yaml` 의 `roi_px`·`workspace_xy`·`max_jump_m` 은 실측 근거가 있는 값이다(주석 참고). YOLO 로 바꿔도 필터 단계에서 그대로 쓴다.
- `detect_cube` 를 쓰는 분석 도구 4개(§2)가 시뮬 렌더 + HSV 로 가림 분석을 한다. 이름 변경 시 함께 고치고 셀프테스트(`lab_occlusion_map --selftest`)를 돌린다.
- 시뮬 평가 도구는 `SERVO_FIT_PATH` 환경변수로 서보 모델을 바꿀 수 있다(미설정 = `real/config/servo_fit.yaml`).
- 사용자가 결정할 것: §9 세 가지 + v2b 활성 전환 + `runs/A_sym_v8`, `runs/B_dr_v8` 의 커밋된 개인 경로 정리 여부.

### 11.5 진행 기록 (다음 에이전트가 이어서 채움)
| 날짜 | 노드 | 결과·증거 | 커밋 |
|---|---|---|---|
| 12/09 | 계획 | 이 문서 작성 | 30c6cfa |
| 12/10 | Y6 | ultralytics 8.4.231 + torchvision 0.24.1(CPU) 설치. numpy 1.26.4·torch 2.9.1·opencv 4.11 그대로(제약 파일). 실습 PC용 Python 3.10 오프라인 묶음 35개(343 MB, `real/models/offline_wheels/`, gitignore)를 네트워크 없는 새 3.10 venv 에 설치해 `YOLO("yolov8n-obb.pt")` 로드까지 확인. `pip download` 가 실행 파이썬(3.12) 기준으로 의존 조건을 평가해 3.11 전용 패키지를 끌어오는 문제 → uv 로 3.10 목록 고정(`requirements-yolo-py310.lock`) | d67e22d |
| 12/10 | Y3 | `real/lab/capture_frames.py`: PNG + `index.csv`(관절 6·`/cube_obs`·나이), 키 입력 태그/일시정지, `--selftest` PASS. WSL jazzy 가짜 발행자 관통 확인. 저장 비용 1.6 ms/장. 개발 WSL 에서 921 KB 영상이 3.5 Hz 로 떨어지는 것은 DDS 단편화(27 §1.2 A3, `ros2 topic hz` 도 동일)이고 실습실은 `fastdds_lan.xml` 로 20 Hz(12/07). 수집 목록·절차 docs/25 §8 | d67e22d |
| 12/10 | Y1 | `corners_to_detection` 분리(두 탐지기 공용), `vision_yolo.py`(전처리 = ROI + 가로 ×1.3333, 결과 복원, 라벨 규약), `cube_detector` YOLO 전용 + `--model`/`--conf`, `detect_cube_hsv` 개명·호출처 3곳 갱신, `real.yaml` HSV 키 → `detector.label_assist`, `r1/*.yaml` 재생성. **HSV 결과 30장 리팩터 전후 비트 동일**, 꼭짓점 주입 시 HSV 와 비트 동일(unsquash 1) / 1e-12 m(1.3333). `tests/test_vision_yolo.py` 8/8. 회귀 10묶음 rc 0, 셀프테스트 5종 PASS, `check_vision_sim` 수치 동일, PARITY OK | d67e22d |
| 12/10 | 근거 | 작업판 호모그래피에 직하점·높이 고정 아핀 카메라 적합: fx/fy = **0.7494**(비등방 축소 기대값 0.75), 아핀 잔차 0.14 px → `unsquash_x 1.3333` 실측 근거 | — |
| 12/10 | Y2 | `tools/yolo_sim_data.py`: 실물 정합 카메라(작업판 재투영 0.32 px rms, 최대 0.76), 16:9 렌더 → INTER_AREA 640x480(Jetson 과 같음), 가시율 분할 렌더로 양성(≥0.6)/음성(<0.25)/ignore. 조명 과노출(헤드라이트 기본값)로 주황이 노랑으로 포화되던 것을 고침: 큐브 픽셀 중 실물 HSV 범위 비율 중앙값 0.00 → 1.00 | d67e22d |
| 12/10 | Y7 | `tools/yolo_data.py`(프레임 라벨 CSV ↔ YOLO-OBB 데이터셋, 세션 단위 분할, selftest PASS), `tools/yolo_label_assist.py`(HSV 초안·근접 팔 ignore·모델 초안·대조 시트·사람 수정), `tools/train_yolo.py`, `tools/eval_yolo_cube.py`(실행 경로 탐지기로 G2~G6 + 같은 프레임 HSV). 합성 프레임으로 HSV 초안 대 참값: 존재 일치 68/68, 중심 오차 중앙값 0.20 px·p95 0.58 px. 2 epoch 관통 시험 통과 | d67e22d |
| 12/10 | Y4 | `real/models/cube_obb_sim.pt`: 합성 3,000장(양성 2,209·음성 610·ignore 181), 세션 분할 train 1,501 / val 376 / test 942, 30 epoch(CPU 약 4 분/epoch). 첫 시도는 세션 16개 해시 분할에서 검증셋이 0장이라 학습 전 중단(가드 동작) → 세션 이름에 샤드 접두어를 붙이고 검증·시험 세션을 지정. **시험 942장(실행 경로 탐지기)**: 재현율 99.2 %, 위치 오차 중앙값 0.67 mm·p95 1.67 mm, yaw 1.35°·6.7°, 틀린 위치(>10 mm)·오검출 0. 같은 프레임 HSV: 재현율 72.0 %(가림 `hover` 57.6 %), 오차 0.24·0.94 mm, yaw 2.97°·13.9°. 결과 `reports/yolo/sim_v1_test.yaml`. **합성 수치일 뿐 실물 성능 근거가 아니다**(실물은 Y5c) | d67e22d |
| 12/10 | G6 | 개발 WSL CPU 추론 지연(예열 후 200장, `detect` 전체): threads 2 = p50 45.1·p95 101.6 ms, **threads 4 = 39.5·57.5 ms**, threads 8 = 43.4·70.4 ms → `real.yaml threads: 4`. p95 가 목표 50 ms 보다 조금 크다. 실습 PC 에서 `cube_detector` 로그 `infer p95` 로 다시 판정하고, 넘으면 imgsz 352·ONNX 를 비교한다 | — |

| 12/11 | distract2 후속 평가 | 212장 검토(양성180/음성18/ignore14), conf=0.5 동일198장: 미세조정 G5 0 vs 합성52. 위치 p95 1.83 vs 67.99 mm. 미세조정 G3 중앙값5.68도 미달. 온라인 G6 미실행. reports/yolo/real_20261211_distract2_review.md 참조 | 미커밋 |
| 12/11 | 독립 시험·온라인 | 새 음성76+가림132장: 미세조정 G5 0 vs 합성82. 전환22장 별도 위치 오류0 vs18. 카메라/관절/관측 약20 Hz. 시계 복원 후 미세조정 지연 p95 16.9/20.5 ms. reports/yolo/real_20261211_online_followup.md 참조 | 미커밋 |
| 12/11 | 카메라 좌표 재정합 | 목표0.390/0 유지. 격자24점 RMS12.198→0.937mm, 미사용11점1.187mm RMS. 실물 목표큐브 동일박스12.620→0.395mm. 추가 RL 없음. reports/release_1211/camera_registration_report.md | 미커밋 |
