#!/bin/bash
# W11 C2 학습 (A_front_v2). 사용: bash reports/c2_eval/train_v2.sh [run_name] [extra exp yaml...]
cd "$(dirname "$0")/../.."
export PYTHONPATH=$PWD OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MUJOCO_GL=glfw
RUN=${1:-A_front_v2}; shift || true
/usr/bin/time -v ~/termproject/.venv/bin/python -m pickplace.train --exp config/exp_A_front_v1.yaml config/exp_A_front_v1_r1.yaml \
  config/exp_A_front_v2.yaml "$@" --run "$RUN" --init-from runs/A_front_v1_r1/policy_best.zip
