#!/bin/bash
# W11 단계 4: 러너 계약 수정 후 러너 경로 재평가 (100 Hz, 같은 seed, 같은 스위트). before = faults/summary_c3_A_front_v2.yaml
# r1 measured 행은 measured 비트 동일 확인용(수정 전과 같아야 함).
cd "$(dirname "$0")/../.."
export PYTHONPATH=$PWD OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MUJOCO_GL=glfw
~/termproject/.venv/bin/python reports/jitter_fix/eval_faults.py \
  --runs A_front_v2_view:best A_front_v2_view:final A_front_v2_r1cmd:best A_front_v1_r1:best \
  --presets none raw+chc+freeze --suites ideal occ_real real_fit --jetson tick,hz=100 --workers 2 \
  --out reports/c2_eval/faults --tag contract_fix
