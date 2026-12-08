#!/usr/bin/env bash
# W8 A2d 주기 비교 행렬 (termproject/ 에서 실행). 결과: reports/tick_sync/matrix/summary_<tag>.yaml
# 50 = tick(현행 joints.yaml 50 Hz) · P1 = tick,hz=100 · P2 = tick,sync=time_interp(lead = joints.yaml tick_sync_lead_ticks)
# 서보 모델 틱당 한계: ramp(W6 기본, 정책 램프 vmax) / write_speed(joints.yaml 실물 서보 속도 550 tick/s ≈ 0.84 rad/s)
# 기준선 pc(Jetson 모델 없음)는 W6 reports/deadband_comp/matrix 수치를 쓴다(기본 경로 비트 동일 확인됨).
set -u
cd "$(dirname "$0")/../.."
export PYTHONPATH=$PWD OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=${PY:-python}
OUT=reports/tick_sync/matrix
S="ideal ideal_boundary occ_real"
J="tick tick,hz=100 tick,sync=time_interp tick,servo=write_speed tick,hz=100,servo=write_speed tick,sync=time_interp,servo=write_speed"
run() { tag=$1; shift; echo "=== $tag $(date +%T)"; $PY reports/jitter_fix/eval_faults.py --workers 2 --out $OUT --tag "$tag" "$@" 2>&1 | grep -v -i warn; }
run r1 --runs A_front_v1_r1:final --presets raw+chc+freeze --suites $S --jetson $J
run p90 --runs A_sym_horiz_p90:final --presets none --suites $S --jetson $J
echo "=== done $(date +%T)"
