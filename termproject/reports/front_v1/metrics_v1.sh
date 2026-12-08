#!/bin/bash
cd /mnt/c/WorkSpace/ROS_TermPJT/termproject
bash reports/front_v1/run_metrics.sh A_front_v1 final
bash reports/front_v1/run_metrics.sh A_front_v1 best
export PYTHONPATH=$PWD MUJOCO_GL=glfw OMP_NUM_THREADS=1
~/termproject/.venv/bin/python reports/front_v1/analyze.py vis --run A_sym_horiz_p90 --which final --procs 3 > reports/front_v1/A_sym_horiz_p90_final_vis.log 2>&1
~/termproject/.venv/bin/python reports/front_v1/analyze.py vis --run A_sym_horiz_p90_uni --which best --procs 3 > reports/front_v1/A_sym_horiz_p90_uni_best_vis.log 2>&1
echo ALL_DONE
