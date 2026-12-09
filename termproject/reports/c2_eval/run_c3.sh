#!/bin/bash
# W11 C3 평가 일괄 (학습 종료 후 단독 실행, 동시 프로세스 ≤ 2).  사용: bash reports/c2_eval/run_c3.sh [RUN=A_front_v2]
set -u
cd "$(dirname "$0")/../.."
export PYTHONPATH=$PWD OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MUJOCO_GL=glfw
PY=~/termproject/.venv/bin/python
RUN=${1:-A_front_v2}
O=reports/c2_eval
VIEW=${RUN}_view
$PY $O/make_views.py --src $RUN --dst $VIEW
[ -d runs/A_front_v2_r1cmd ] || $PY $O/make_views.py --src A_front_v1_r1 --dst A_front_v2_r1cmd --action-base commanded --bound 0.12
# ① 명목 110 (run_config 계약 = commanded, env 는 eval_nominal 덮어쓰기)
( $PY -m pickplace.evaluate --run $RUN --which best  --env-exp config/exp_A_front_v2_eval_nominal.yaml --tag nominal_best
  $PY -m pickplace.evaluate --run $RUN --which final --env-exp config/exp_A_front_v2_eval_nominal.yaml --tag nominal_final ) > $O/${RUN}_nominal.log 2>&1 &
[ -f runs/A_front_v2_r1cmd/eval_nominal_best/summary.json ] || \
  $PY -m pickplace.evaluate --run A_front_v2_r1cmd --which best --tag nominal_best > $O/r1cmd_nominal.log 2>&1
wait
# ② env 경로 real_fit 고정 (DR 없음, 강도 1, tick 100)
( $PY -m pickplace.evaluate --run $RUN --which best  --env-exp config/exp_A_front_v2_eval_realfit.yaml --tag env_realfit_best
  $PY -m pickplace.evaluate --run $RUN --which final --env-exp config/exp_A_front_v2_eval_realfit.yaml --tag env_realfit_final ) > $O/${RUN}_env_realfit.log 2>&1 &
( [ -f runs/A_front_v2_r1cmd/eval_env_realfit_best/summary.json ] || \
    $PY -m pickplace.evaluate --run A_front_v2_r1cmd --which best --env-exp config/exp_A_front_v2_eval_realfit.yaml --tag env_realfit_best
  [ -f runs/A_front_v1_r1/eval_env_realfit_best/summary.json ] || \
    $PY -m pickplace.evaluate --run A_front_v1_r1 --which best --env-exp config/exp_A_front_v2_eval_realfit.yaml --tag env_realfit_best ) > $O/r1_env_realfit.log 2>&1 &
wait
# ③ 러너 경로 (Jetson 100 Hz). none = real.yaml 배치 블록(integral trim 켬), raw+chc+freeze = trim 없음(W5 최소)
RUNS="$VIEW:best $VIEW:final"
[ -f $O/faults/.r1_done ] || RUNS="$RUNS A_front_v2_r1cmd:best A_front_v1_r1:best"
$PY reports/jitter_fix/eval_faults.py --runs $RUNS --presets none raw+chc+freeze \
  --suites ideal occ_real real_fit real_fit_pan0 real_fit_pan_hi --jetson tick,hz=100 --workers 2 \
  --out $O/faults --tag c3_${RUN} > $O/${RUN}_faults.log 2>&1
touch $O/faults/.r1_done
# W11 계약 수정 후 pan 감도 보충 (v2·r1 commanded: ideal/occ/real_fit 는 run_contract_fix.sh 결과)
if [ ! -f $O/faults/.pan_fix_done ]; then
  $PY reports/jitter_fix/eval_faults.py --runs A_front_v2_view:best A_front_v2_view:final A_front_v2_r1cmd:best \
    --presets none raw+chc+freeze --suites real_fit_pan0 real_fit_pan_hi --jetson tick,hz=100 --workers 2 \
    --out $O/faults --tag contract_fix_pan > $O/contract_fix_pan.log 2>&1 && touch $O/faults/.pan_fix_done
fi
# ④ 계약 확인
$PY -m tools.check_runner_parity --run $VIEW > $O/${RUN}_parity.log 2>&1
$PY -m tools.check_runner_parity --run A_front_v1_r1 >> $O/${RUN}_parity.log 2>&1
# 떨림·끌림·가시율 (명목 env, W4/W9 같은 도구)
J="$VIEW:best $VIEW:final"; [ -f $O/.r1_metrics_done ] || J="$J A_front_v2_r1cmd:best A_front_v1_r1:best"
$PY reports/jitter_fix/jitter_metrics.py --runs $J --workers 2 > $O/${RUN}_jitter.log 2>&1
for w in best final; do
  $PY $O/analyze_out.py drag --run $VIEW --which $w --procs 2 > $O/${RUN}_${w}_drag.log 2>&1
  $PY $O/analyze_out.py vis  --run $VIEW --which $w --procs 2 > $O/${RUN}_${w}_vis.log 2>&1
done
if [ ! -f $O/.r1_metrics_done ]; then
  for r in A_front_v2_r1cmd A_front_v1_r1; do
    $PY $O/analyze_out.py drag --run $r --which best --procs 2 > $O/${r}_best_drag.log 2>&1
    $PY $O/analyze_out.py vis  --run $r --which best --procs 2 > $O/${r}_best_vis.log 2>&1
  done
  touch $O/.r1_metrics_done
fi
echo C3_DONE
