#!/usr/bin/env bash
# W7 step 1: run the stock tools.replay_real_log on the 6 in-range no-release trials (fidelity check).
cd "$(dirname "$0")/../.." || exit 1
source ~/termproject/.venv/bin/activate
export PYTHONPATH=$PWD OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
for f in 171022_trial4 171405_trial5 181941_trial6 183255_trial4 202931_trial3 204040_trial3; do
  echo "### $f"
  python3 -m tools.replay_real_log --csv "logs/real/20261217_${f}.csv" --run A_front_p25_h1 \
    --config real/config/real.yaml --out reports/real_inrange/replay_real_log 2>&1 | sed -n '1,8p'
done
