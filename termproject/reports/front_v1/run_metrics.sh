#!/bin/bash
# usage: bash reports/front_v1/run_metrics.sh RUN WHICH   (cwd = termproject)
set -e
export PYTHONPATH=$PWD OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MUJOCO_GL=glfw
P=~/termproject/.venv/bin/python
R=$1; W=$2
$P reports/jitter_fix/jitter_metrics.py --runs $R:$W --workers 3 > reports/front_v1/${R}_${W}_jitter.txt 2>&1
$P reports/front_v1/analyze.py drag --run $R --which $W --procs 3 > reports/front_v1/${R}_${W}_drag.log 2>&1
$P reports/front_v1/analyze.py vis --run $R --which $W --procs 3 > reports/front_v1/${R}_${W}_vis.log 2>&1
echo done $R $W
