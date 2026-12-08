"""[진단 W1b] env.step 경로의 카메라 1e-12 잡음(env._camera_measurement 의 `+ 1e-12`)이 성공률을 좌우하는지 확인.
변형: as_is / zero_noise(잡음 항 제거) / runner_like(잡음 제거 + 측정 xy 를 float 그대로)
  python reports/runner_parity/env_noise_probe.py --run A_sym_horiz_p90 --which final --seeds 30
"""
from __future__ import annotations
import argparse, concurrent.futures, sys
from collections import Counter
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def one(t):
    run, which, var, seed = t
    from pickplace.env import PickPlaceEnv
    from pickplace.geometry import fold_quarter
    from tools.sim_faults import load_run_bundle
    cfg, model = load_run_bundle(run, which)
    env = PickPlaceEnv(config=cfg)
    if var != "as_is":
        def cam(gp, env=env):
            xy = env.cube_pos()[:2].copy(); yaw = env.cube_yaw()
            if var == "noise_1e-6":
                xy = xy + env.np_random.normal(0, 1e-6, 2); yaw = yaw + env.np_random.normal(0, 1e-6)
            return xy, (fold_quarter(yaw) if env.obs_variant == "sym" else yaw)
        env._camera_measurement = cam
    obs, info = env.reset(seed=seed); done = False
    while not done:
        a, _ = model.predict(obs, deterministic=True)
        obs, _, te, tr, info = env.step(a); done = te or tr
    return var, seed, bool(info["is_success"]), info["end_reason"]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--run"); ap.add_argument("--which")
    ap.add_argument("--seeds", type=int, default=30); ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    V = ["as_is", "zero_noise", "noise_1e-6"]
    with concurrent.futures.ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(one, [(a.run, a.which, v, s) for v in V for s in range(a.seeds)]))
    for v in V:
        rs = [r for r in res if r[0] == v]
        print(f"{a.run}:{a.which} {v:11s} {sum(r[2] for r in rs)}/{len(rs)}  {dict(Counter(r[3] for r in rs if not r[2]))}")


if __name__ == "__main__":
    main()
