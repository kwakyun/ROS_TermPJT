# deadband_comp — Jetson 쪽 서보 불감대 보상 (W6)

보상 코드: `jetson_ws/src/termproject_hw/termproject_hw/hardware_interface.py` `compute_deadband_comp` (단일 소유자).
시뮬 연결: `tools/sim_faults.py` `JetsonModel` (faults 키 `jetson`) — PC 목표(20 Hz) → Jetson 틱(control_hz)마다
램프 → 보상 → `ServoModel`, 보상기 측정은 publish_hz(20 Hz) 로만 갱신. `jetson` 없으면 기존 경로(비트 동일).

실행 (`termproject/` 에서 `PYTHONPATH=$PWD OMP_NUM_THREADS=1`):
```
bash reports/deadband_comp/run_matrix.sh                       # 전체 행렬 → matrix/
python reports/jitter_fix/eval_faults.py --runs A_front_v1_r1:final --presets raw+chc+freeze \
    --suites joint_db_day2 occ_real --jetson pc tick adaptive,eps=0.008,rev=0.01,hz=100
python reports/deadband_comp/diag_comp.py --jetson stall --seeds 0 1   # 틱별 기록 → diag/ (저장소에 두지 않음)
```
`--jetson` 문법: `pc`(Jetson 없음 = W5 경로) | `tick[,hz=..]`(보상 off) | `<mode>[,eps=..][,rel=..][,dbs=..][,mv=..][,ns=..][,mx=..][,lu=..][,ld=..][,rev=..][,init=..][,hz=..]`.

| 폴더 | 내용 |
|---|---|
| `matrix/` | **최종 표** (run_matrix.sh). r1_main / r1_alt / r1_trim / p90_main / p90_notrim |
| `smoke/` | 설계 반복 기록. smoke~smoke6 은 보상 코드 중간판(stall 시간초과 잠금, adaptive 정지 전용 학습 등)이라 수치 비교에 쓰지 않는다. smoke7~9 는 최종 코드 |

추가 지표(eval_faults): `a10_mm`·`adz_rev_db`(jitter_metrics 정의, grasped_est 구간), `jet_write_tv_rad_s`(팔 관절 쓰기 값 총변화/s),
`jet_write_rev_s`(쓰기 값 증감 반전/s), `jet_comp_frac`(보상 걸린 틱 비율), `jet_overshoot_rad`(측정이 멈춘 명령을 지나친 최대량),
`jet_track_err_mrad`(|램프 명령 − 측정| 평균), `jet_db_hat_max`(adaptive 학습값 최대).
