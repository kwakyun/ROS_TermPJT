#!/usr/bin/env bash
# W7: 관측 치환 분석 + 편향 0 시뮬 대조를 병렬(2 프로세스) 실행
H="$(dirname "$0")"
bash "$H/run_py.sh" reports/real_inrange/obs_attribution.py > "$H/obs_attribution.log" 2>&1 &
bash "$H/run_py.sh" reports/real_inrange/sim_release_trace.py --seeds 0 1 2 3 4 --bias-modes zero \
  --out reports/real_inrange/sim_zero_bias > "$H/sim_zero_bias.log" 2>&1 &
wait
echo done
