#!/bin/bash
# 메모리 제약(WSL 12 GB 공유)으로 1 프로세스 순차 실행
cd /mnt/c/WorkSpace/ROS_TermPJT/termproject
export PYTHONPATH=$PWD OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MUJOCO_GL=glfw
P=~/termproject/.venv/bin/python
$P reports/front_v1/analyze.py vis --run A_front_v1 --which final --procs 1 > reports/front_v1/A_front_v1_final_vis.log 2>&1
$P reports/jitter_fix/jitter_metrics.py --runs A_front_v1:best --workers 1 > reports/front_v1/A_front_v1_best_jitter.txt 2>&1
$P reports/front_v1/analyze.py drag --run A_front_v1 --which best --procs 1 > reports/front_v1/A_front_v1_best_drag.log 2>&1
$P reports/front_v1/analyze.py vis --run A_sym_horiz_p90 --which final --procs 1 > reports/front_v1/A_sym_horiz_p90_final_vis.log 2>&1
echo ALL_DONE
