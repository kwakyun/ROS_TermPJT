#!/usr/bin/env bash
# W9 보정 조합 확인 (PC 경로): r1 최소 vs 배치 블록 vs +trim / p90 real.yaml 전체 vs W1b 최소 vs trim 끔
set -u
cd "$(dirname "$0")/../.."
export PYTHONPATH=$PWD OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=${PY:-python}
OUT=reports/real_fit_eval/comp
S="real_fit real_fit_pan0 real_fit_pan_hi"
run() { tag=$1; shift; echo "=== $tag $(date +%T)"; $PY reports/real_fit_eval/eval_diag.py --workers 2 --out $OUT --tag "$tag" "$@" 2>&1 | grep -v -i warn; }
run r1 --runs A_front_v1_r1:final --presets none raw+chc+trim+freeze raw+chc raw+chc+trim --suites $S --jetson ${J:-pc}
run p90 --runs A_sym_horiz_p90:final --presets raw+close_hold+trim+freeze raw+close_hold+freeze full-trim --suites $S --jetson ${J:-pc}
echo "=== done $(date +%T)"
