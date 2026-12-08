#!/usr/bin/env bash
# W9 1차: PC 경로(pc) + Jetson 현행 50 Hz(tick, joints.yaml tick_sync off) × r1 최소 조합 / p90 real.yaml 전체
set -u
cd "$(dirname "$0")/../.."
export PYTHONPATH=$PWD OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=${PY:-python}
OUT=reports/real_fit_eval/phase1
S="ideal ideal_boundary occ_real real_fit real_fit_pan0 real_fit_pan_hi real_fit_db real_fit_pan0_db real_fit_pan_hi_db"
run() { tag=$1; shift; echo "=== $tag $(date +%T)"; $PY reports/real_fit_eval/eval_diag.py --workers 2 --out $OUT --tag "$tag" "$@" 2>&1 | grep -v -i warn; }
run r1 --runs A_front_v1_r1:final --presets raw+chc+freeze --suites $S --jetson pc tick
run p90 --runs A_sym_horiz_p90:final --presets none --suites $S --jetson pc tick
echo "=== done $(date +%T)"
