#!/bin/bash
cd "$(dirname "$0")/../.." && source ~/termproject/.venv/bin/activate && export PYTHONPATH=$PWD OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 MUJOCO_GL=egl && eval "$@"
