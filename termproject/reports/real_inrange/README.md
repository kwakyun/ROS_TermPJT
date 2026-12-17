# reports/real_inrange — 12/17 학습 범위 안 실물 실패 분석 (2026-12-18)

동결 정책 `A_front_p25_h1/policy_final.zip`을 그대로 둔 채 12/17 실물 로그로 범위 안 실패의 원인을 분석했다. 로봇은 구동하지 않았다. 다음 실습 순서는 [docs/46](../../../docs/46_실습_인수인계_1218.md)에 있고, 배경은 [docs/45](../../../docs/45_확장범위_재학습_기각_1218.md)에 있다.

## 보고서

| 파일 | 작업 | 결론 한 줄 |
|---|---|---|
| [no_release_diag.md](no_release_diag.md) | W7 잡고 미개방 6회 | 운반 높이에서 손 안 판독이 −X로 9~13 mm 치우쳐 그립점이 +X로 과주행한다. 실물 운반 관측이 학습 개방 분포 밖이다. 러너 래치·추정기 +X 오차 가설은 기각했다. |
| [empty_close_diag.md](empty_close_diag.md) | W8 범위 안 빈 닫힘 9회 | 정책 고유 겨냥 가설은 기각했다. 1순위 원인은 실물 접근 지연 × 시계 구동 닫기이며, `real_fit` 서보 0.5에서 재현됐다. 권장 1순위는 pan·wrist_flex 서보 실측과 접근 지연 보정이다. |
| [inhand_hold_result.md](inhand_hold_result.md) | W10 미개방 대책 | 러너 옵션 `inhand_height_mode: none\|hold\|comp`를 추가했고 기본값은 none(비트 동일)이다. hold는 비권장이고, comp는 편향 크기에 의존한다. 실물 판정 절차는 §4에 있다. |

## 스크립트·데이터 묶음

`termproject/`에서 WSL venv로 실행한다(`source ~/termproject/.venv/bin/activate; export PYTHONPATH=$PWD`). 모두 읽기 전용 분석이며 ROS는 필요 없다. 회차 목록과 오프셋은 12/17 기준으로 고정돼 있다.

| 묶음 | 파일 | 용도 |
|---|---|---|
| W7 미개방 | `no_release_replay.py` → `replay/` | 러너 경로 충실 재생, 큐브 x·z 스윕, fkhold 반사실 |
| | `run_replay_real_log.sh` → `replay_real_log/` | 수정 전 `tools.replay_real_log` 출력(충실도 낮음, 기록용) |
| | `inhand_bias_vs_z.py` → `.json`, `cycle_stats.py`, `timeline_dump.py`, `peek_tail.py` | 손 안 판독 − FK 그립점의 높이별 차이, 하강 순간 튐, 시계열 덤프 |
| | `sim_release_trace.py` → `sim_real_bias/`, `sim_zero_bias/`, `sim_table.py` | 같은 포즈 시뮬 개방 대조 |
| | `sim_height_bias.py` → `sim_height_bias/`, `run_w7_hb.sh` | 시뮬 높이 편향 주입(env 경로) |
| | `obs_attribution.py`, `obs_keep_one.py`, `attr_table.py`, `joint_compare.py` | 관측 묶음 치환 실험 |
| W8 빈 닫힘 | `empty_close_diag.py replay\|sweep\|sim` | 충실 재생(`replay_fidelity.json`), 운동학 스윕(`sweep_rollout.csv`), 시뮬 재현(`sim_repro_*.csv`) |
| | `hybrid_openloop.py` → `hybrid.csv`, `openloop_close.csv` | 실물 재생 → 이상 추종 전환, 닫힘 틱 개방 루프 교란 |
| | `run_cf.sh`, `run_cf2.sh`, `run_cf3.sh`, `env_realfit.yaml` | 대안(시계 재매핑·가드·hold) 시뮬 반사실, 진단 전용 평가 오버레이 |
| | `summarize_*.py`, `traj_table.py`, `base_reset_stats.py`, `real_remaining.py`, `sim_vs_real_track.py`, `end_reasons.py` → `*.txt` | 요약표 |
| W10 손 안 보정 | `inhand_sim.py` → `inhand_sim/`, `inhand_sim_zb/` | 러너 경로(`sim_faults.run_episode`) 폐루프 시뮬, none/hold/comp |
| | `inhand_replay.py` → `inhand_replay.json` | 12/17 회차 개방 루프 재생 |
| | `inhand_tests.sh`, `inhand_dod_fast.sh`, `inhand_run.sh` | 관련 단위 테스트, DoD fast, venv 래퍼 |
| 공용 | `run_py.sh`, `run_w7_batch.sh` | WSL 실행 보조. `run_py.sh`는 로컬 ASCII 심볼릭 링크 `~/w7_mandarin_tp`가 있어야 한다(다른 PC에서는 `termproject/`에서 직접 `python3`를 실행). |

`*_v1_hold_only.*`는 W10 첫 판(hold만 구현) 기록이다. `__pycache__/`는 git 제외 대상이다.
