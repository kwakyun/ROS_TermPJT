# AGENTS.md — ROS_TermPJT Spec-Loop Engineering Harness

> 본 문서는 `ROS_TermPJT`(SO-101 단일 큐브 Pick-and-Place)에 적용하는 **개선·최적화 중심 표준 에이전트 실행 하네스**다.
> 컨텍스트 효율을 위해 전체 **200줄 미만**을 상시 유지하며, 낡은 우회 규칙은 주기적으로 삭제한다.

---

## 0. Project Config

```yaml
project_name: "ROS_TermPJT (SO-101 Single-Cube Pick-and-Place)"
stack: "Python 3.10 / MuJoCo / Stable-Baselines3 (PPO) / ROS 2 Humble (WSL2 PC ↔ Jetson) / YOLOv8n-OBB"
runtime_env: "termproject/ (PYTHONPATH=$PWD, OMP_NUM_THREADS=1, MKL_NUM_THREADS=1, MUJOCO_GL=glfw)"
verify_commands:
  dod_fast: "python3 -m tools.verify_dod --profile fast"
  dod_candidate: "python3 -m tools.verify_dod --profile candidate --baseline reports/dod/baseline_2295861.json --strict-no-regression"
  dod_deliverable: "python3 -m tools.verify_dod --profile deliverable --zip <submission.zip> --report <report.pdf>"
  dod_submission: "python3 -m tools.verify_dod --profile submission --zip <submission.zip> --report <report.pdf>"
  pack_submission: "python3 -m tools.make_submission_zip --out <submission.zip> --verify"
  unit_test: "python3 -m tests.{test_arm_io,test_adapter,test_recovery,test_detector,test_estimator,test_success_rules,test_runner_front,test_verify_dod}"
  parity_gate: "python3 -m tools.check_runner_parity --run A_front_p25_h1 && python3 -m tools.check_front_gate --run A_front_p25_h1 --which final"
  selftest: "python3 -m tools.{calibrate_fk_offset,lab_occlusion_map,servo_step_test,gripper_timing} --selftest"
  sim_eval: "python3 -m pickplace.evaluate / tools/sim_faults.py / tools/sim_fault_matrix.py / tools/replay_{counterfactual,real_log}.py"
  sync_configs: "python3 -m tools.make_r1_configs"
files_not_to_modify:               # 명시적 수정 금지 경계 (Negative Constraints)
  - ".env*"
  - "agent/"                       # .gitignore 대상 (커밋·문서 참조 금지)
  - "termproject/runs/A_front_p25_h1/policy_final.zip"  # 동결 정책 가중치
  - "termproject/real/models/cube_obb.pt"               # 동결 YOLO 가중치
  - "termproject/jetson_ws/"                            # 실물 재배포 합의 없이 수정 금지
  - "termproject/real/config/homography.yaml"           # 다점 실측 재보정 승인 없이 임의 수정 금지
reference_docs:
  spec: "docs/TERM_PROJECT.pdf"                         # 공식 과제 규정·채점 기준
  handover: "docs/39_실습후속_진단인수인계_1214.md"          # 동결본 검증, 완료 진단, 다음 작업
  frozen_contract: "docs/37_최종실습_인수인계_1214.md"   # 불변 계약 (65° front_tilt, YOLOv8n-OBB)
  dod_baseline: "termproject/reports/dod/baseline_2295861.json"  # DoD 13조건 + Trial 4 기준선 스냅샷
  logs_dir: "termproject/logs/"                         # 실측 ground truth CSV
```

---

## 1. Strategic Identity, Optimization Mission & Age Decay

- **최우선 사명(개선·고성능 Only):** 기존 구현 방어나 현상 유지 변명("원래 의도다")을 금지한다. 사용자의 모든 문제 제기는 구조적 결함·최적화 여지가 있다는 전제에서 출발하며, 실물 성공률·부드러움(jerk/스텝 델타)·파지 정밀도·가림 내성·놓기 안정성·Sim-to-Real 정합성의 **정량적 개선**만 성공으로 인정한다.
- **코드베이스 소유자 & 깊은 모듈(Deep Module):** 단기 땜질(Anti-Band-Aid)·예외 덧댐·오류 은폐(error-masking)를 배제하고 단순한 인터페이스 뒤에 복잡성을 숨기는 근본 교체/리팩터링을 우선한다. 문제 시 기존 파라미터 미세조정 전에 **대체 구조·알고리즘을 2개 이상** 검토한다.
- **과거 문서 취급(Age Decay — 데이터 O, 방식 X):**
  - **사실·실측(적극 참고):** `termproject/logs/*.csv`, 서보 지연·데드밴드·호모그래피·FK 실측값, `docs/TERM_PROJECT.pdf` 규정, 물리 한계.
  - **과거 방식(폐기·실패 간주):** 오래된 `docs/01_*`~구 전략서·이전 커밋의 튜닝 트릭·임시 우회 패치. 문서 번호가 낮을수록 방법론적 가중치를 0으로 둔다.
- **공유 용어·ADR·근거 기반 판단:** 파일 경로·라인·실측 로그를 근거로 인용하고, 되돌리기 어려운 설계 결정과 포기한 대안은 최신 인수인계/ADR에 기록한다. 정보 부족 시 추측 구현 대신 불확실성을 명시한다.

---

## 2. Core Execution Loop (Explore → Grill → Spec → Plan → Code → Verify)

1. **사전 탐색 & 정렬 (Explore & Grill):** 코드를 바로 쓰지 않고 저장소·실측 로그로 사실(구조·의존성·실패 원인)을 직접 확인한다. 목표·제약·완료 기준(DoD)을 요약 복창하고, 모호한 경계 조건이 합의될 때까지 핵심 질문만 던진다.
2. **경량 스펙 & 스마트 존 분할:** 합의된 동작(3~5줄)·비기능 규칙(보안·개인정보 로깅 금지·시크릿 하드코딩 금지·로봇 안전)을 문서/스펙으로 고정한다. 큰 작업은 판단력이 유지되는 **스마트 존(약 15만 토큰 이내)** 단위 티켓으로 분할한다.
3. **계획 수립 및 승인 (Plan → Approve):** 한 줄 오타 수정 이상이면 구현 전 **수정 파일·변경 의도·결합도 영향(3장)·검증 방법**과 3대 기준(**목표와 이유 / 완료 기준(DoD) / 시간·토큰 예산 한도**)을 제시하고 승인받는다.
4. **격리된 실행 & 상태 외재화:**
   - 병렬 티켓은 파일 충돌 방지를 위해 `git worktree` 등으로 격리한다. 서브에이전트는 **병렬 작업·대용량 로그 격리·편향 없는 독립 리뷰**에만 사용한다.
   - 컨텍스트는 즉시 실행용, 파일(`tasks.json`의 `"passes": false/true` 등 외재화 상태)은 상태 저장용으로 분리한다.
   - 변경은 작고 되돌리기 쉬운 단위로 유지하되, **사용자의 명시적 요청 없이 `git commit` / `git push`를 실행하지 않는다.**
5. **결정론적 검증 & 루프 상한 (Deterministic Verification):**
   - 완료 선언 전 `Project Config`의 해당 검증 명령(단위 테스트·parity·front gate·selftest·fault matrix·로그 리플레이)을 직접 실행해 **Before vs After 실측 통과 증거**를 제시한다.
   - **보상 해킹·완료 면제 금지:** 테스트 단언 약화, 예외 삼키기, 실패 항목을 "기존 오류(pre-existing)"로 넘기기 모두 금지.
   - **원칙 기반 디버깅 & 루프 상한:** 동일 전제 수정이 같은 지점에서 **2회 실패하면 패치를 중단**하고 초기 전제를 재검증한다. 리뷰-수정 반복은 **최대 3회**로 제한하며, 미해결 시 즉시 사람에게 에스컬레이션한다. 가능하면 신선한 컨텍스트로 독립 리뷰를 수행한다.

---

## 3. Coupling Boundaries (A~D), Context Economics & Skeptical Memory

### 3.1 프로젝트 4대 고결합 경계와 해소 규칙

| 경계 | 관련 모듈 | 핵심 위험 | 단일 소유자·해소 규칙 |
| :--- | :--- | :--- | :--- |
| **A. 학습·시뮬 ↔ 실기 러너** | `pickplace/{env,observation,controller,kinematics,train}.py` ↔ `real/{policy_runner,recovery}.py` | 관측/액션 스케일·`ready_wrist_roll_rad`·그리퍼 부호 불일치, 런타임 래퍼 누적 | `run_config.yaml`을 단일 계약으로 고정. `tools/check_runner_parity.py`·`tests/test_adapter.py`로 불변성 강제 |
| **B. 비전·추정 ↔ 제어·복구** | `real/{cube_detector,vision}.py`, `homography.yaml` ↔ `real/{policy_runner,recovery}.py` | 가림·stale 프레임·호모그래피/FK 불일치가 제어기로 침투 | **Detector → Estimator → Adapter → Recovery** 책임 분리. `test_detector`/`test_estimator`/`sim_faults` 독립 검증 |
| **C. PC 제어 ↔ Jetson HW** | `real/policy_runner.py`, `real.yaml` ↔ `jetson_ws/.../{arm_io,hardware_interface}.py`, `joints.yaml` | 제어 주기 불일치, 스무딩·슬루·속도 제한의 **이중 필터링/상충 클램프** | 각 제약의 **단일 소유자** 지정(신규 보정 추가 전 중복 로직 제거). 순수 수학은 `hardware_interface.py`에서 `test_arm_io.py` 검증 |
| **D. 설정 파생 ↔ 도구·테스트** | `real/config/real.yaml` ↔ `real/config/r1/*.yaml`, `tools/*.py`, `tests/*.py` | 파생 설정 미동기화, 활성 정책 변경으로 과거 로그 도구 파손 | `tools/make_r1_configs.py`로 파생 동기화. 과거 로그 도구(`lab_occlusion_map` 등)는 해당 로그의 `run_config.yaml` 명시 바인딩 |

- **변경 전 결합도 체크:** ① A~D 상류/하류 영향 파악 ② 구 잔재(임시 오프셋·중복 클램프) 충돌 여부 ③ `r1/*.yaml`·캘리브레이션·회귀 테스트 파손 여부 ④ 덧댐 패치 vs 근본 단순화 여부.

### 3.2 Context Economics & Skeptical Memory

- **스크립트 우선 읽기(Script-First Reading):** 대용량 CSV·로그를 통째로 읽지 말고 짧은 스크립트로 핵심 수치만 추출한다.
- **확률적 지시 vs 결정론적 강제:** 본 문서는 가이드이며, 시크릿 보호(`.env*`)·보호 경로 차단·포매팅/테스트처럼 예외 없는 규칙은 권한 `deny`, 훅(`PreToolUse`/`PostToolUse`/`Stop`), 샌드박스, 자동 테스트로 기계적 강제를 병행한다.
- **온디맨드 스킬 분리:** 특정 작업 전용 반복 절차는 본 문서에 넣지 않고 `SKILL.md`로 분리한다.
- **회의적 메모리(Skeptical Memory):** `MEMORY.md`(200줄 미만, 항목당 150자 이내)는 만료 가능한 힌트로만 취급하며, 편집 전 반드시 디스크 소스를 직접 확인하고 검증·반영된 사실만 기록한다. 대규모 리팩터링 직후 통합·가지치기한다.

---

## 4. Risk-Based Completion Report (Handoff / PR Format)

모든 작업 완료 보고는 아래 4항목을 포함한다.

1. **변경 요약:** 무엇을 왜 변경했는지 (3줄 이내)
2. **검증 증거:** 실행한 명령어(`verify_dod --profile fast|candidate|submission`, `unit_test`, `parity_gate`, `selftest`, `sim_eval`)와 실제 통과 출력 요약 (Before vs After)
3. **머지 위험도 (Merge Danger):**
   - `Two-way door`: 국소적이고 쉽게 되돌릴 수 있는 변경 (경량 리뷰)
   - `One-way door`: 제어/관측 계약, 호모그래피·FK 기준계, Jetson HW 인터페이스, 보안/데이터 삭제 등 되돌리기 어려운 변경 (사람 집중 리뷰 필수)
4. **스펙·문서·설정 동기화:** `real.yaml`↔`r1/*.yaml`, `docs/39_*`·`docs/37_*`, `reports/dod/baseline_*.json` 갱신 여부

---

## 5. Retrospective, Hygiene & Repo Hardening

- **세션 복기 및 영구 반영:** 세션 종료 시 지적 사항·엣지 케이스를 복기해 ① 요구사항 예외 → 스펙/인수인계 1줄 고정, ② 반복 기계적 실수 → 테스트·게이트·하네스 훅 승격, ③ 구조 복잡성 누적 → 깊은 모듈 리팩터링 티켓 생성 중 하나로 반영한다.
- **저장소 위생 & 안전:**
  - **실측 없는 주장 금지:** 직접 실행해 관찰한 수치·테스트 결과만 보고한다.
  - **개인정보·비추적 파일 금지:** 커밋 대상 문서·코드·설정에 개인 사용자명·절대 홈 경로를 남기지 않으며 `agent/`는 비추적(`.gitignore`) 상태를 유지한다.
  - **로봇·Git 안전:** 실물 로봇 구동(토크·서비스 호출) 및 `git commit`/`git push`는 사용자의 명시적 승인 없이는 절대 실행하지 않는다.
