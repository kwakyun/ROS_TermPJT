#!/bin/bash
# W8 반사실 2차: 파지 창 가드, 시계 배율 1.25 (관측 편향 +8 mm, 시드 0-4)
set -e
E=reports/real_inrange/env_realfit.yaml
P="python3 reports/real_inrange/empty_close_diag.py sim --seeds 0 1 2 3 4 --jobs 4 --biases 0.008"
$P --env-exp $E --servo-strength 0.5 --grasp-guard --tag _rf050_guard
$P --grasp-guard --tag _nominal_guard
$P --env-exp $E --servo-strength 0.5 --time-stretch 1.25 --tag _rf050_k125
echo CF2_DONE
