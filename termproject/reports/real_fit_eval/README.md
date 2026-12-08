# real_fit_eval — W9 (docs/26 단계 B, G_B)

실물형 서보 프리셋(W7 real_fit*) 에서 r1·p90 재평가 + 실패 단계 분리. 보고서: `agent/plan24/results/W9.md`.

- `eval_diag.py` : run_episode 그대로 + 단계(approach/lift/carry/place)·추종 오차·trim 집계 (eval_faults 스위트·프리셋·--jetson 재사용)
- `diag_stall.py`: 1회차 추적 (측정/명령 제어점, 관절 갭, 행동)
- `run_phase1.sh` (pc, 50 Hz) · `run_phase2.sh` (100 Hz P1) · `run_comp.sh` (러너 보정 조합, `J=` 경로) · `run_carry.sh` (trim_mode carry)
- 결과: `phase1/ phase2/ comp/ carry/` (summary_*.yaml, episodes_*.csv), `*_run.log`, `diag_r1_*.txt`, `diag/`
