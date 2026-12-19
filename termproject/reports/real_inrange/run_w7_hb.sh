#!/usr/bin/env bash
# W7: 높이 의존 손 안 판독 편향 시뮬 (hb = -10, -6 mm) 병렬 2 프로세스
H="$(dirname "$0")"
bash "$H/run_py.sh" reports/real_inrange/sim_height_bias.py --hb -0.010 > "$H/sim_height_bias_hb-10.log" 2>&1 &
bash "$H/run_py.sh" reports/real_inrange/sim_height_bias.py --hb -0.006 > "$H/sim_height_bias_hb-6.log" 2>&1 &
wait
echo done
