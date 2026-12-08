"""[진단] 러너 보정 스택 소거 시험: sim_faults ideal(plan_a) seed 0..9, 어댑터 설정 변형별 성공.
  python reports/jitter_fix/diag_runner_stack.py <run> <which>   (VARS 를 바꿔 다른 조합 시험)
"""
import sys, concurrent.futures as cf
sys.path.insert(0, ".")
from tools.sim_faults import run_episode
from tools.eval_horizontal_grasp import RAW_IDEAL_ADAPTER_OFF as RAW
VARS = {
 "raw all off": dict(RAW),
 "raw + guard": {**RAW, "approach_guard_z_m": 0.055},
 "raw + close_hold": {**RAW, "close_hold_q_rad": 0.16},
 "raw + trim": {**RAW, "trim_ki": 4.5},
 "raw + smooth/delta": {**RAW, "target_smooth_alpha": 0.70, "max_arm_target_delta_rad": 0.04},
 "raw + recovery": {**RAW, "recovery_enabled": True},
}
def one(t):
    run, which, name, seed = t
    r = run_episode(run=run, faults={"plan_a": True}, adapter_cfg=VARS[name], seed=seed, which=which, use_recovery=True)
    return run, which, name, seed, r["success"], r["end_reason"], r["final_margin_mm"]
run = sys.argv[1]; which = sys.argv[2]
tasks = [(run, which, n, s) for n in VARS for s in range(10)]
with cf.ProcessPoolExecutor(3) as ex:
    res = list(ex.map(one, tasks))
for n in VARS:
    rs = [r for r in res if r[2] == n]
    print(f"{run}:{which} {n:20s} {sum(r[4] for r in rs)}/10", [ (r[3], r[5][:8], r[6]) for r in rs if not r[4]])
