#!/bin/bash
cd /mnt/c/WorkSpace/ROS_TermPJT/termproject
export PYTHONPATH=$PWD OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MUJOCO_GL=glfw
P=~/termproject/.venv/bin/python
for W in final best; do
  $P reports/jitter_fix/jitter_metrics.py --runs A_front_v1_r1:$W --workers 1 > reports/front_v1/A_front_v1_r1_${W}_jitter.txt 2>&1
  $P reports/front_v1/analyze.py drag --run A_front_v1_r1 --which $W --procs 1 > reports/front_v1/A_front_v1_r1_${W}_drag.log 2>&1
done
$P reports/front_v1/analyze.py vis --run A_front_v1_r1 --which final --procs 1 > reports/front_v1/A_front_v1_r1_final_vis.log 2>&1
$P reports/front_v1/eval_deadband.py A_front_v1_r1:final A_front_v1_r1:best > reports/front_v1/deadband_env_r1.log 2>&1
$P -m tools.trace_sim_episode --run A_front_v1_r1 --which final --seed 3 --out reports/front_v1 > reports/front_v1/trace_r1_final_seed3.txt 2>&1
$P reports/front_v1/w3tools.py release --run A_front_v1_r1 --which final --modes per_joint --steps trace stats --procs 1 > reports/front_v1/w3_release_r1.log 2>&1
$P reports/front_v1/w3tools.py drag --run A_front_v1_r1 --which final --procs 1 > reports/front_v1/w3_drag_r1.log 2>&1
$P reports/front_v1/render_scenes.py --run A_front_v1_r1 --which final --seeds 3 9 1018 > reports/front_v1/render_r1.log 2>&1
echo ALL_DONE
