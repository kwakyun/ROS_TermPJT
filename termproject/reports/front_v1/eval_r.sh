#!/bin/bash
cd /mnt/c/WorkSpace/ROS_TermPJT/termproject
export PYTHONPATH=$PWD OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
P=~/termproject/.venv/bin/python
for r in A_front_v1_r1 A_front_v1_r2; do for w in final best; do
  $P -m pickplace.evaluate --run $r --which $w --tag nominal_$w > reports/front_v1/eval_${r}_$w.log 2>&1
  $P reports/front_v1/analyze.py yaw --run $r --tag nominal_$w > /dev/null 2>&1
done; done
echo ALL_DONE
