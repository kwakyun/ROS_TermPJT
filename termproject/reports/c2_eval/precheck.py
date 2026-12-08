"""W11 C2 사전 점검: r1 best 를 재학습 없이 env 경로에서 commanded 기준으로 돌려 커리큘럼 출발점을 본다.

python reports/c2_eval/precheck.py --dyn 0|1 --tick off|100 [--base commanded|measured] [--bound 0.12] [--strengths 0 0.2 0.5 1]
"""
import argparse, copy, time
import numpy as np, torch
from stable_baselines3 import PPO
from pickplace.env import PickPlaceEnv, load_config
torch.set_num_threads(1)
ap = argparse.ArgumentParser()
ap.add_argument("--dyn", type=int, default=0)
ap.add_argument("--tick", default="100")
ap.add_argument("--base", default="commanded")
ap.add_argument("--bound", type=float, default=0.12)
ap.add_argument("--preset", default="real_fit")
ap.add_argument("--strengths", nargs="*", type=float, default=[0.0, 0.2, 0.5, 1.0])
ap.add_argument("--policy", default="runs/A_front_v1_r1/policy_best.zip")
ap.add_argument("--seeds", type=int, default=20)
a = ap.parse_args()
base = load_config("config/exp_A_front_v1.yaml", "config/exp_A_front_v1_r1.yaml")
m = PPO.load(a.policy, device="cpu")
SEEDS = range(50000, 50000 + a.seeds)
for s in a.strengths:
    c = copy.deepcopy(base)
    if a.preset != "none":
        c["sim"].update(servo_preset=a.preset, servo_dynamics=bool(a.dyn))
    c["sim"]["jetson_tick"] = a.tick if a.tick == "off" else int(a.tick)
    if a.base != "measured":
        c["control"]["action_base"] = a.base
        c["control"]["action_base_bound_rad"] = a.bound
    env = PickPlaceEnv(config=c)
    if a.preset != "none":
        env.set_servo_strength(s)
    ok = 0; ends = {}; steps = []; t0 = time.time()
    for sd in SEEDS:
        obs, _ = env.reset(seed=sd); done = False; n = 0
        while not done:
            act, _ = m.predict(obs, deterministic=True); obs, _, te, tr, info = env.step(act); done = te or tr; n += 1
        ok += int(info["is_success"]); ends[info["end_reason"]] = ends.get(info["end_reason"], 0) + 1; steps.append(n)
    print(f"preset={a.preset} base={a.base} bound={a.bound} tick={a.tick} dyn={a.dyn} s={s}: {ok}/{len(SEEDS)} "
          f"{ends} mean_steps={np.mean(steps):.0f} ({time.time()-t0:.0f}s)", flush=True)
