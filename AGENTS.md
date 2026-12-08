# AGENTS.md — 개선·최적화 중심 에이전트 운용 지침

이 문서는 본 저장소(`ROS_TermPJT`, SO-101 단일 큐브 Pick-and-Place)에서 작업하는 모든 AI 에이전트가 따라야 하는 **최우선 행동 규칙**이다.

---

## 1. 최우선 사명: 오직 개선과 고성능

1. **작업의 유일한 목적은 성능·신뢰도·품질의 실질적 개선이다.**
   - 기존 구현을 유지하거나 방어하는 것은 목표가 아니다.
   - 실물 성공률, 동작 부드러움(jerk/스텝 델타), 파지 정밀도, 가림(occlusion) 내성, 목표 놓기(place & release) 안정성, 시뮬레이션-실물 정합성(Sim-to-Real)을 **정량적으로 끌어올리는 것**만이 성공 기준이다.
2. **사용자의 모든 요청은 “현재 방식이 잘못되었거나 비최적이기 때문”에 시작된다.**
   - 사용자가 문제를 제기하거나 변경을 요청하면, 현재 코드/설정/정책에 **구조적 결함 또는 최적화 여지가 있다고 전제**한다.
   - “원래 이렇게 설계되었다”, “기존 방식의 의도다” 같은 현상 유지성 변명은 금지한다.
   - 요청된 증상만 땜질하지 말고, **개선할 부분 · 고쳐야 할 방식 · 최적화할 구조**를 근본 원인 수준에서 함께 탐구해 제시한다.

---

## 2. 과거 문서·히스토리 취급 규칙 (데이터는 활용, 방식은 폐기)

과거 기록은 **사실(데이터)**과 **해법(방식)**을 엄격히 분리해서 읽는다.

| 구분 | 대상 예시 | 취급 원칙 |
| :--- | :--- | :--- |
| **사실·실측 데이터 (참고 O)** | `termproject/logs/*.csv`, 실물 실패 영상/로그 분석 수치, 서보 지연·데드밴드·가림률·호모그래피·FK 오차 측정값, `docs/TERM_PROJECT.pdf` 과제 규정, 하드웨어 물리 한계 | **적극 참고.** 가설 검증과 대안 설계의 근거(ground truth)로 사용한다. |
| **과거 방법·전략·구조 (참고 X / 실패로 간주)** | 오래된 `docs/01_*` ~ 구버전 개선 계획서·전략서, 이전 커밋의 튜닝 트릭·임시 우회 패치, 구 정책/설정 관성 | **실패했거나 한계가 드러난 방식으로 간주.** 그대로 답습하거나 기준점(anchor)으로 삼지 않는다. |

### 세부 규칙
- **시간 감쇠(Age Decay) 원칙**: 문서 번호가 낮거나 오래된 문서일수록 **방법론적 가중치를 0에 가깝게 무시**한다. 오래된 문서를 열어야 한다면 오직 수치·규정·실측 데이터만 추출하고, 거기 적힌 접근법은 버린다.
- **기존 방식 외 대안 우선 탐색**: 문제가 생기면 “기존 파라미터를 조금 더 비틀기” 전에, **기존 방식 자체를 대체하거나 단순화할 더 나은 접근법**이 있는지 먼저 2개 이상 검토한다.
- **패치 누적 금지(Anti-Band-Aid)**: 실패한 전제 위에 예외 처리·오프셋·래퍼를 계속 덧대지 않는다. 근본 원인(환경/정책/관측/하드웨어 인터페이스)을 고칠 수 있다면 덧댄 우회 코드를 제거하고 원천을 교체한다.

---

## 3. 개선·최적화 작업 절차

모든 개선 작업은 다음 순서를 따른다.

1. **현 방식의 실패 원인 분해**: 실측 로그(`termproject/logs/`), 코드, 물리/제어 제약에서 **무엇이 왜 깨지는지**를 사실 데이터로 특정한다.
2. **대안 설계 (기존 방식 부정 출발)**:
   - “현재 구조를 뜯어고치거나 다른 알고리즘/표현/제어 구조로 바꾸면 어떻게 되는가?”를 우선 묻는다.
   - 구조 교체(근본 해결) vs 국소 최적화의 트레이드오프를 비교하되, 장기적으로 단순하고 결합도가 낮은 쪽을 우선한다.
3. **결합도 영향 평가 (4장 필수 확인)**: 제안한 방식이 타 모듈·설정·도구·실기/시뮬 계약에 만드는 결합도를 사전에 식별하고 차단한다.
4. **정량 검증(Before vs After)**:
   - 시뮬 평가, fault matrix, 실측 로그 리플레이, 단위 테스트/셀프테스트로 **실측 수치 개선과 회귀 없음**을 증명한 뒤에만 완료로 보고한다.

---

## 4. 결합도(Coupling) 문제 진단 및 해소 가이드

이 프로젝트는 **학습(시뮬) ↔ 실기 러너 ↔ 비전/추정 ↔ Jetson 서보 ↔ 설정/도구/테스트**가 강하게 맞물려 있다. 새로운 방식으로 개선·최적화를 시도할 때 가장 빈번한 실패 원인은 **숨은 결합도(hidden coupling)**다.

### 4.1 프로젝트의 4대 고결합 경계와 대응 규칙

| 경계 | 관련 모듈 | 대표 결합도 위험 | 해소·관리 규칙 |
| :--- | :--- | :--- | :--- |
| **A. 학습·시뮬 ↔ 실기 러너** | `termproject/pickplace/{env,observation,controller,kinematics,train}.py` ↔ `termproject/real/{policy_runner,recovery}.py` | 관측 벡터 순서/스케일, 액션 스케일, `ready_wrist_roll_rad`, 그리퍼 부호/오프셋, `run_config.yaml`과 `real.yaml` 불일치, 런타임 몽키패치 누적 | 정책 인터페이스는 `run_config.yaml`을 단일 계약(Single Source of Contract)으로 삼는다. 런타임 변환 래퍼를 늘리기보다 정책/환경 계약 자체를 정합시키고, `tools/check_runner_parity.py`와 `tests/test_adapter.py`로 불변성을 강제한다. |
| **B. 비전·추정 ↔ 제어·복구** | `termproject/real/{cube_detector,vision}.py`, `homography.yaml` ↔ `termproject/real/{policy_runner,recovery}.py` | 손목 가림(occlusion), stale 프레임, 픽셀→월드 호모그래피와 FK 기준계 불일치가 제어기 로직 내부로 침투 | **측정(Detector) → 추정/게이팅(Estimator) → 제어(Adapter) → 복구(Recovery)**의 책임을 분리한다. 제어기가 픽셀·HSV·카메라 세부에 의존하지 않게 하고, `tests/test_detector.py`, `tests/test_estimator.py`, `tools/calibrate_fk_offset.py`, `tools/sim_faults.py`로 경계별 독립 검증한다. |
| **C. PC 제어 ↔ Jetson 하드웨어** | `termproject/real/policy_runner.py`, `real.yaml` ↔ `termproject/jetson_ws/src/termproject_hw/termproject_hw/{arm_io,hardware_interface}.py`, `termproject/jetson_ws/src/termproject_hw/config/joints.yaml` | 제어 주기 불일치(PC vs Jetson), 스무딩/슬루레이트/속도 제한의 **이중 필터링 또는 상충 클램프**로 인한 지연·진동 | 각 제약(목표 평활화, 관절 델타 제한, 서보 램프/가속도)의 **단일 소유자(Single Owner)**를 명확히 지정한다. Jetson 제어 로직 중 순수 수학/안전 검증은 ROS 비의존 함수(`hardware_interface.py`)로 분리해 PC에서 `tests/test_arm_io.py`로 즉시 검증 가능하게 유지한다. |
| **D. 설정 파생 ↔ 도구·테스트** | `termproject/real/config/real.yaml` ↔ `real/config/r1/*.yaml`, `termproject/tools/*.py`, `termproject/tests/*.py` | `real.yaml` 수정 후 파생 설정 미동기화, 활성 정책 변경이 과거 로그 기반 도구/셀프테스트를 암묵적으로 깨뜨림 | 파생 설정은 생성 스크립트(`tools/make_r1_configs.py`)로 일관 갱신한다. 과거 실측 로그 회귀/셀프테스트(`lab_occlusion_map.py` 등)는 현재 활성 `real.yaml` 정책에 결합시키지 말고 해당 로그의 `run_config.yaml`을 명시적으로 바인딩한다. |

### 4.2 개선 구현 시 결합도 해소 5대 원칙

1. **계약(Contract) 우선, 내부 구현 은닉**
   - 모듈 간 데이터 교환(좌표계, 단위 `m`/`rad`, 관절 순서, 상태 플래그)은 암묵적 가정 대신 명시적 설정 키·타입·어댑터 경계로 고정한다.
2. **단일 진실 공급원(Single Source of Truth)**
   - 같은 물리 상수(예: 목표 좌표, 큐브 크기, 손목 롤 기준각, 관절 한계, 오프셋)를 두 파일에 하드코딩하지 않는다.
3. **단일 책임 및 중복 제어 제거**
   - 새로운 제어기·필터·게이팅을 추가할 때는 **기존에 겹치는 보정 로직을 먼저 찾아 제거하거나 대체**한다. “구 방식 + 신 방식” 동시 활성화는 이중 지연·발진·디버깅 불가의 주원인이다.
4. **독립 테스트 및 롤백 가능성(Feature Flag / Clean Seam)**
   - 새 방식은 기존 경로와 깔끔한 경계(seam)에서 교체 가능하게 설계하고, 순수 함수/어댑터 단위 테스트와 fault 시뮬레이션(`tools/sim_faults.py`)으로 외부 의존성 없이 검증할 수 있게 만든다.
5. **변경 전 결합도 체크리스트 (필수 자문)**
   - [ ] 이 변경이 의존하거나 영향을 주는 상류/하류 모듈(A~D 경계)을 모두 파악했는가?
   - [ ] 기존 실패 방식의 잔재(임시 오프셋, 구 가드, 중복 클램프)와 충돌하거나 이중 적용되지 않는가?
   - [ ] 파생 설정(`r1/*.yaml`), 캘리브레이션 도구(`calibrate_fk_offset.py`), 회귀 테스트가 암묵적 기본값 변경으로 깨지지 않는가?
   - [ ] 지금 추가하는 코드가 결합도를 높이는 **덧댐 패치**인가, 아니면 결합도를 낮추는 **근본 교체/단순화**인가?

---

## 5. 정량 검증 및 저장소 위생 규칙

### 5.1 변경 후 필수 검증 루프 (WSL 기준)
- 경로: `termproject/` (`PYTHONPATH=$PWD`, `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, MuJoCo 렌더링 시 `MUJOCO_GL=glfw`)
- **단위 회귀 테스트**:
  - `tests/test_arm_io.py`, `tests/test_adapter.py`, `tests/test_recovery.py`, `tests/test_detector.py`, `tests/test_estimator.py`, `tests/test_success_rules.py`
- **도구 셀프테스트**:
  - `tools/calibrate_fk_offset.py --selftest`, `tools/lab_occlusion_map.py --selftest`, `tools/servo_step_test.py --selftest`, `tools/gripper_timing.py --selftest`
- **성능·내성 정량 평가**:
  - 정책 변경 시 `python -m pickplace.evaluate` (공식 10시드 + 확장 100시드)
  - 실기 러너·비전·복구 변경 시 `tools/sim_faults.py` / `tools/sim_fault_matrix.py` 및 실측 로그 리플레이(`tools/replay_counterfactual.py`, `tools/replay_real_log.py`)

### 5.2 저장소 위생
- **실측 없는 주장 금지**: 직접 실행해 관찰한 수치·테스트 결과만 보고한다.
- **비추적/개인정보 금지**: `agent/`는 `.gitignore` 대상이며, 커밋되는 문서·코드·설정에 개인 사용자명이나 절대 홈 경로를 남기지 않는다.
- **Git 정책**: 사용자가 명시적으로 요청하지 않는 한 `git commit` 또는 `git push`를 실행하지 않는다.
