# tick_sync — Jetson–PC 제어 주기 정합 (W8, docs/26 A2)

결론과 수치는 `agent/plan24/results/W8.md` 에 있다.

- `run_matrix.sh`: A2d 행렬. 비교 대상은 r1·p90 × {50 Hz `tick`, P1 `tick,hz=100`, P2 `tick,sync=time_interp`} × 서보 {ramp, write_speed} × {ideal, ideal_boundary, occ_real} 이다. 결과는 `matrix/` 에 쓴다.
- `bus_budget.py` → `bus_budget.txt`: `hardware_interface.estimate_bus_time_s` 로 만든 시나리오별 틱 소요 추정이다. 실측은 `arm_io` 의 `tick stats` 로그로 한다.
- `diag_trace.py <run> <which> <preset> <suite> <seed> <jetson spec...>`: 한 회차를 방식별로 돌려 PC 주기 이동량의 교대 정도(alt)와 운반 a_dz 반전을 출력한다.
- `smoke.py`, `smoke/`: P2 설계 반복(lead 0 / 1 / 2.5, 서보 모델) 스모크 결과다.
- `smoke_servo_preset.py` → `.txt`: W7 `servo_preset` 연결을 확인한다. ideal 프리셋은 기본 경로와 trace 가 동일하다.

eval_faults Jetson spec 키(W8 추가)
- `sync=off|time_interp`: 틱 동기 방식.
- `lead=<틱>`: time_interp 의 앞섬.
- `servo=ramp|write_speed`: 서보 모델의 틱당 이동 한계.
- 지정하지 않은 키는 `joints.yaml` 값을 쓴다.
