# runner_front — 앞 접근 정책(A_front_v1_r1)의 실물 러너 경로 sim_faults (W5, docs/24 Phase 4)

실행 방법: `termproject/` 에서 `PYTHONPATH=$PWD OMP_NUM_THREADS=1` 로 아래 명령을 돌린다.
```
python reports/jitter_fix/eval_faults.py --runs A_front_v1_r1:final --presets <프리셋...> --out reports/runner_front/<폴더>
python reports/runner_front/diag_deadband.py --preset raw+chc+trim+freeze --suite joint_db_day2 --seeds 0 1 2
```
- 프리셋 문법은 `eval_faults.preset_cfg` 를 따른다.
  - `raw` = `ADAPTER_ALL_OFF`, `chc` = close_hold 계약값(run_config), `close_hold` = 구 0.16, `key=value` = 직접 지정.
- 모든 실행에서 real.yaml runner 위에 `by_approach.front_tilt` 블록을 고른 뒤(`select_runner_cfg`), 그 위에 프리셋을 덮는다.

| 폴더 | 내용 | 주의 |
|---|---|---|
| `final/` | **최종 표**: none(real.yaml front 블록) / raw / raw+chc+freeze / raw+chc+trim+freeze | 최종 블록 |
| `deadband/` | 불감대 대안 비교(trim carry, trim_ki 2/8, remap+recenter, trim 단독) | 최종 블록 |
| `guard/` | approach_guard 켬 → ideal 0/10, boundary 0/27 | 최종 블록 |
| `pre/` | 이식 전 코드(close_hold 0.16 만 가능) raw, raw+close_hold+trim+freeze | 블록 없음(공용 jaw offset −0.0055) |
| `round1/` | chc 조합 5종 | 블록 없음(공용 jaw offset) → 최종과 같은 조건 |
| `block1/`, `block2/`, `carry1/`, `remap1/`, `recenter1/` | 중간 블록(jaw offset 0 으로 끈 상태) | jaw offset 0 이 occ_real 9 → 4/10 원인임을 찾은 기록. 수치 비교에는 `final/`, `deadband/` 를 쓴다 |
| `diag/` | 스텝별 기록(단계·trim·관절 오차·관측) | `diag_deadband.py` 출력 |
