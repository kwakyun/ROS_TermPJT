#!/usr/bin/env bash
# W13 T3(램프 속도 배율 vs) + T4a(단계 도달) 후보 평가. WSL: bash reports/w13_sim/run_w13.sh <tag> <suites...>
#   예) bash reports/w13_sim/run_w13.sh realfit real_fit real_fit_pan0 real_fit_pan_hi
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH=$PWD OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MUJOCO_GL=glfw
PY=${PY:-~/termproject/.venv/bin/python}
TAG=$1; shift
BAND="band,band=real_fit,ff=real_fit:tau,rev=0.005,hz=100,servo=write_speed"
# real.yaml runner.run = A_sym_horiz_p90, which = final (러너 기본값)
"$PY" reports/jitter_fix/eval_faults.py \
  --runs A_front_v1_r1:best A_front_v2_r1cmd:best A_front_v2b_view:best "A_sym_horiz_p90:final@raw+chc+freeze,none" \
  --presets raw+chc+freeze --suites "$@" \
  --jetson tick,hz=100 tick,hz=100,vs=0.5 tick,hz=100,vs=0.7 "$BAND" "$BAND,vs=0.7" \
  --workers 4 --out reports/w13_sim --tag "$TAG"
