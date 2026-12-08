"""[진단 W1b] env.step 경로 vs 러너 경로(RAW 보정 off + 변형) 성공률을 같은 seed 묶음에서 비교.

  python reports/runner_parity/batch_parity.py --runs A_sym_horiz_p90:final A_sym_horiz_p90_uni:best --seeds 30
"""
from __future__ import annotations

import argparse
import concurrent.futures
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.eval_horizontal_grasp import RAW_IDEAL_ADAPTER_OFF as RAW  # noqa: E402

_V7_OFF = {"open_hold_q_rad": None, "release_latch_enabled": False, "estimator_resight_guard": False}
VARIANTS = {
    "env.step": None,
    "TRUE_RAW": dict(_V7_OFF),
    "TRUE_RAW margin0+jump10": {**_V7_OFF, "joint_limit_margin_rad": 0.0, "max_target_jump_rad": 10.0},
    "runner RAW": {},
    "RAW margin0": {"joint_limit_margin_rad": 0.0},
    "RAW jump10": {"max_target_jump_rad": 10.0},
    "RAW margin0+jump10": {"joint_limit_margin_rad": 0.0, "max_target_jump_rad": 10.0},
}


def one(task):
    run, which, vname, seed = task
    if VARIANTS[vname] is None:
        from pickplace.env import PickPlaceEnv
        from tools.sim_faults import load_run_bundle
        cfg, model = load_run_bundle(run, which)
        env = PickPlaceEnv(config=cfg)
        obs, info = env.reset(seed=seed)
        done = False
        while not done:
            a, _ = model.predict(obs, deterministic=True)
            obs, _, te, tr, info = env.step(a)
            done = te or tr
        return run, which, vname, seed, bool(info["is_success"]), info["end_reason"]
    from tools.sim_faults import run_episode
    r = run_episode(run=run, faults={"plan_a": True}, adapter_cfg={**RAW, **VARIANTS[vname]}, seed=seed,
                    which=which, use_recovery=True)
    return run, which, vname, seed, r["success"], r["end_reason"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--variants", nargs="*", default=list(VARIANTS))
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    tasks = [(rw.split(":")[0], rw.split(":")[1], v, s) for rw in a.runs for v in a.variants for s in range(a.seeds)]
    with concurrent.futures.ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(one, tasks))
    for rw in a.runs:
        run, which = rw.split(":")
        for v in a.variants:
            rs = [r for r in res if r[0] == run and r[1] == which and r[2] == v]
            ok = sum(r[4] for r in rs)
            s10 = sum(r[4] for r in rs if r[3] < 10)
            print(f"{rw:26s} {v:20s} {ok:2d}/{len(rs)} (seed0-9 {s10}/10)  {dict(Counter(r[5] for r in rs if not r[4]))}")


if __name__ == "__main__":
    main()
