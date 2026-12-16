#!/bin/bash
cd "$1" || exit 9
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONPATH=$PWD MUJOCO_GL=egl
~/termproject/.venv/bin/python -m tools.verify_dod --profile fast --check-determinism --json-out "$2" 2>&1 | tail -40
