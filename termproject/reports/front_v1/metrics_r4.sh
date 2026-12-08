#!/bin/bash
cd /mnt/c/WorkSpace/ROS_TermPJT/termproject
export PYTHONPATH=$PWD OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MUJOCO_GL=glfw
P=~/termproject/.venv/bin/python
R=A_front_v1_r4
$P reports/front_v1/eval_deadband.py $R:final $R:best > reports/front_v1/deadband_env_${R}.log 2>&1
for W in final best; do
  $P -m pickplace.evaluate --run $R --which $W --tag nominal_$W > reports/front_v1/eval_${R}_$W.log 2>&1
  $P reports/front_v1/analyze.py yaw --run $R --tag nominal_$W > /dev/null 2>&1
  $P reports/jitter_fix/jitter_metrics.py --runs $R:$W --workers 1 > reports/front_v1/${R}_${W}_jitter.txt 2>&1
  $P reports/front_v1/analyze.py drag --run $R --which $W --procs 1 > reports/front_v1/${R}_${W}_drag.log 2>&1
done
$P reports/front_v1/analyze.py vis --run $R --which final --procs 1 > reports/front_v1/${R}_final_vis.log 2>&1
echo ALL_DONE
