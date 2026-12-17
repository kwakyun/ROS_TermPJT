#!/bin/bash
# W8 반사실 3차: 접근 단계 시계 붙잡기 (관측 편향 +8 mm, 시드 0-4)
set -e
E=reports/real_inrange/env_realfit.yaml
P="python3 reports/real_inrange/empty_close_diag.py sim --seeds 0 1 2 3 4 --jobs 4 --biases 0.008"
$P --env-exp $E --servo-strength 0.5 --clock-hold --tag _rf050_hold
$P --clock-hold --tag _nominal_hold
echo CF3_DONE
