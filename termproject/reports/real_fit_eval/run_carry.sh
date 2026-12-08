#!/usr/bin/env bash
# W9 코디네이터 요청 (W10 진단): 러너 trim_mode carry (= action_base commanded 의 러너 구현) bound 0.06/0.12/0.20
# Jetson 100 Hz (W8 P1). (a) 현행 블록(integral trim)은 phase2(p90 none)·comp(r1 none) 결과를 쓴다.
set -u
cd "$(dirname "$0")/../.."
export PYTHONPATH=$PWD OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=${PY:-python}
OUT=reports/real_fit_eval/carry
S=${S:-"real_fit real_fit_pan0 real_fit_pan_hi real_fit_db"}
C="trim_mode=carry+trim_carry_bound_rad"
run() { tag=$1; shift; echo "=== $tag $(date +%T)"; $PY reports/real_fit_eval/eval_diag.py --workers 2 --out $OUT --tag "$tag" "$@" 2>&1 | grep -v -i warn; }
run r1${T:-} --runs A_front_v1_r1:final --presets ${R1P:-raw+chc+freeze+$C=0.06 raw+chc+freeze+$C=0.12 raw+chc+freeze+$C=0.2} --suites $S --jetson tick,hz=100
run p90${T:-} --runs A_sym_horiz_p90:final --presets ${P90P:-raw+close_hold+freeze+$C=0.06 raw+close_hold+freeze+$C=0.12 raw+close_hold+freeze+$C=0.2} --suites $S --jetson tick,hz=100
echo "=== done $(date +%T)"
