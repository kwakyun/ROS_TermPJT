#!/bin/bash
# W8 반사실 시뮬 4종(관측 편향 +8 mm, 시드 0-4) — termproject/ 에서 venv 활성 후 실행
set -e
E=reports/real_inrange/env_realfit.yaml
P="python3 reports/real_inrange/empty_close_diag.py sim --seeds 0 1 2 3 4 --jobs 4 --biases 0.008"
$P --env-exp $E --servo-strength 0.5 --tag _rf050
$P --env-exp $E --servo-strength 0.5 --time-stretch 1.5 --tag _rf050_k15
$P --env-exp $E --time-stretch 1.5 --tag _rf100_k15
$P --time-stretch 1.5 --tag _nominal_k15
echo CF_DONE
