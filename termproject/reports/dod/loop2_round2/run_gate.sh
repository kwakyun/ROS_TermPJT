#!/bin/bash
# usage: run_gate.sh <termproject_dir> <id>
cd "$1" || exit 9
OUT=/mnt/c/Users/내문서/AppData/Roaming/orca/chat-scratch/a18e7cc176fdd5deaae72d23d971f8b4
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONPATH=$PWD MUJOCO_GL=egl
~/termproject/.venv/bin/python -u -m tools.verify_dod --profile candidate --baseline reports/dod/baseline_2295861.json \
  --strict-no-regression --min-trial4-lift 1 --min-trial4-success 3 --check-determinism --workers ${WORKERS:-2} \
  --json-out "$OUT/loop2_$2.json" > "$OUT/loop2_$2.log" 2>&1
echo "EXIT=$?" >> "$OUT/loop2_$2.log"
