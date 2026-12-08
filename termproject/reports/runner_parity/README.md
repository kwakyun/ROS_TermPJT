# W1b — 러너 경로 vs env.step 격차 진단

## 결론
- W1 의 "보정을 모두 끈 러너 경로 4~6/10" 은 **진단 기준의 오류**였다. 기준으로 쓴 `tools/eval_horizontal_grasp.RAW_IDEAL_ADAPTER_OFF` 는
  V7 놓기 보정(`open_hold_q_rad`, `release_latch_enabled`, `estimator_resight_guard`) 이전에 만들어져, 이 키들이 켜진 채였다.
- 진짜로 전부 끈 설정(`tools/sim_faults.ADAPTER_ALL_OFF`)에서 러너 경로는 env.step 과 같은 성능이다 (30 seed: p90 28/30, uni best 28/30, uni final 29/30 ↔ env.step 27/30, 29/30).
- 틱 추적(`trace_parity.py`): 놓기 보정을 끄고, env 의 1e-12 카메라 잡음을 없애고, `max_target_jump_rad`·`joint_limit_margin_rad` 를 풀면 두 경로가 비트 단위로 같아진다.
  그 상태에서 seed 0~9 의 결말은 비교 가능한 전부에서 일치했다. 남는 차이는 joints.yaml 한계 1.65806 과 모델 한계 1.6580627 사이의 3e-6 rad, float32 관측 반올림이며, 이 차이는 혼돈적으로만 커진다.
- 처음 어긋나는 틱(보정 off 기준, p90 final seed 0): k = 31 (t = 1.55 s), obs[3] wrist_flex. `joint_limit_margin_rad` 0.002 가 명령을 1.65606 에서 잘라서 생긴다 (정책은 1.6581 한계까지 민다).
  그다음 큰 어긋남: k = 126, 목표 위에서 a_grip 이 열림으로 바뀌는 순간 `open_hold` 가 팔 목표를 측정 자세에 고정 (행동은 같은데 목표가 7.6 mrad 다름).

## 파일
- `trace_parity.py` 두 경로 lockstep 틱 비교, `_dbg.py` 특정 틱 구간 상세 출력, `batch_parity.py` 30 seed 성공률 비교,
  `env_noise_probe.py` env 경로의 잡음 민감도 (27/30 로 불변), `batch_parity_v1.txt` (오래된 RAW), `batch_parity_v2.txt` (진짜 전부 off)
- `minset_round*.txt` 최소 보정 탐색 (`reports/jitter_fix/eval_faults.py --presets`), `sim_faults/` 원자료
