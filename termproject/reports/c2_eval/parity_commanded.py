"""W11: commanded 계약의 sim(env) ↔ 러너(PolicyCore) 기준 일치 점검.

tools.check_runner_parity 는 core.mapper(act, q) 를 기준 없이 불러 commanded 를 재현하지 못한다(도구 한계).
여기서는 PolicyCore.step 과 같은 식(action_base(cfg, q, core.last_target))으로 core 목표를 만들어 env 와 비교한다.
  --close-hold keep|off : run_config 의 control.close_hold 를 유지 / 끔
env 는 close_hold 적용 뒤 목표를 다음 기준으로 쓰고, PolicyCore.last_target 은 어댑터(close_hold) 적용 전 목표다.
"""
import argparse, copy
import numpy as np, yaml
from pickplace.controller import PolicyCore, action_base
from pickplace.env import ROOT, PickPlaceEnv
from pickplace.evaluate import load_policy
ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True)
ap.add_argument("--close-hold", default="keep", choices=["keep", "off"])
ap.add_argument("--seeds", type=int, nargs="*", default=[3, 0, 1])
a = ap.parse_args()
cfg0 = yaml.safe_load((ROOT / "runs" / a.run / "run_config.yaml").read_text(encoding="utf-8"))
if a.close_hold == "off":
    cfg0["control"]["close_hold"] = False
model = load_policy(ROOT / "runs" / a.run / "policy_best.zip", cfg0["training"]["algorithm"])
for seed in a.seeds:
    cfg = copy.deepcopy(cfg0)
    env = PickPlaceEnv(config=cfg); core = PolicyCore(cfg, env.kin, model)
    obs, _ = env.reset(seed=seed); core.reset()
    mx, first, n_hold, done, t = 0.0, None, 0, False, 0
    while not done and t < 600:
        act, _ = model.predict(obs, deterministic=True)
        q = env.joint_q()
        q_env, _ = env.action_to_joint_target(act, q)
        q_core, _ = core.mapper(act, q, action_base(cfg, q, core.last_target))
        core.last_target = q_core.copy()
        d = float(np.max(np.abs(q_core[:5] - q_env[:5])))
        if d > 1e-9 and first is None:
            first = t
        mx = max(mx, d)
        h0 = env.close_hold_steps if hasattr(env, "close_hold_steps") else 0
        obs, _, te, tr, info = env.step(act); done = te or tr; t += 1
        n_hold += int(getattr(env, "close_hold_steps", 0) > h0)
    print(f"run={a.run} close_hold={a.close_hold} seed={seed}: max|q_core-q_env|={mx:.3e} first_diff_step={first} "
          f"close_hold_steps={n_hold} end={info['end_reason']}", flush=True)
