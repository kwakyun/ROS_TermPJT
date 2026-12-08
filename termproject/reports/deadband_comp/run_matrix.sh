#!/usr/bin/env bash
# W6 평가 행렬 (termproject/ 에서 실행). 결과: reports/deadband_comp/matrix/summary_<tag>.yaml
set -u
cd "$(dirname "$0")/../.."
export PYTHONPATH=$PWD OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=${PY:-python}
OUT=reports/deadband_comp/matrix
ALL="ideal ideal_boundary occ_real joint_db_day2 joint_db_day2_x0.5 joint_db_day2_x1.5"
C2="adaptive,eps=0.008,rev=0.01"
run() { tag=$1; shift; echo "=== $tag $(date +%T)"; $PY reports/jitter_fix/eval_faults.py --workers 3 --out $OUT --tag "$tag" "$@" 2>&1 | grep -v -i warn; }
# r1 (W5 최소 조합 raw+chc+freeze, trim 없음)
run r1_main --runs A_front_v1_r1:final --presets raw+chc+freeze --suites $ALL \
    --jetson pc tick tick,hz=100 $C2 $C2,hz=100 stall
# r1 대안 A / A' / B (50 Hz)
run r1_alt --runs A_front_v1_r1:final --presets raw+chc+freeze --suites ideal occ_real joint_db_day2 \
    --jetson inverse,eps=0.008 directional dither
# r1 trim 동시 사용
run r1_trim --runs A_front_v1_r1:final --presets raw+chc+trim+freeze --suites ideal occ_real joint_db_day2 \
    --jetson pc tick $C2 $C2,hz=100
# p90 real.yaml 전체(trim 켬)
run p90_main --runs A_sym_horiz_p90:final --presets none --suites $ALL \
    --jetson pc tick tick,hz=100 $C2 $C2,hz=100 stall
# p90 trim 끔
run p90_notrim --runs A_sym_horiz_p90:final --presets full-trim \
    --suites ideal occ_real joint_db_day2 joint_db_day2_x0.5 joint_db_day2_x1.5 \
    --jetson pc tick $C2 $C2,hz=100
echo "=== done $(date +%T)"
