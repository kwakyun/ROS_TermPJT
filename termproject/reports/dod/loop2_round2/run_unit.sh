#!/bin/bash
cd "$1" || exit 9
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONPATH=$PWD MUJOCO_GL=egl
P=~/termproject/.venv/bin/python
$P -m tools.make_r1_configs 2>&1 | tail -3
$P -m tests.test_runner_front 2>&1 | tail -5
$P -m tests.test_adapter 2>&1 | tail -3
