"""[진단] 운반 중 떨림이 정책 없이도(고정 행동) 생기는지 — 제어기/액추에이터(플랜트) 원인 확인.

seed 를 정책으로 진행해 들어올림(stage 2) 직후부터 3 s 동안 행동을 상수로 고정하고 gp_z 10 Hz 진폭과
shoulder_lift 한 스텝 증분 패턴을 본다. 변형: 큐브 유무, 속도 램프(vmax) 해제, 행동 크기.
실행: python -m tools.jitter_plant_test --seed 3
"""
from __future__ import annotations
import argparse
import numpy as np, yaml, mujoco
from pickplace.env import ROOT, PickPlaceEnv
from pickplace.evaluate import load_policy


def trial(model, cfg, seed, const, drop_cube=False, no_ramp=False, uniform=False, steps=60):
    from tools.jitter_counterfactual import with_rate_limit
    # 제어기를 명시 지정 (run_config 기본값과 무관하게 per_joint / uniform 비교)
    env = PickPlaceEnv(config=with_rate_limit(cfg, "uniform" if uniform else "per_joint"))
    obs, info = env.reset(seed=seed); done = False
    while not done:
        a, _ = model.predict(obs, deterministic=True)
        obs, _, term, trunc, info = env.step(a); done = term or trunc
        if info.get("stage", 0) == 2: break
    if no_ramp: env.vmax = env.vmax * 100
    if drop_cube:   # 큐브를 멀리 치워 무부하로
        adr = env.model.jnt_qposadr[mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_JOINT, "object_cube_free")]
        env.data.qpos[adr:adr+3] = [0.2, 0.15, 0.2]; mujoco.mj_forward(env.model, env.data)
    z, lift, tl = [], [], []
    for _ in range(steps):
        env.step(np.array(const, float))
        q = env.joint_q(); z.append(env.kin.fk(q)["grasp_point"][2]); lift.append(q[1]); tl.append(env.policy_target[1])
    z, lift = np.array(z[10:]), np.array(lift[10:])
    dl = np.diff(lift)
    return np.std(np.diff(z)) / 2 * 1000, (np.diff(np.sign(np.diff(dl))) != 0).sum() / (len(dl) * 0.05), np.round(dl[:8], 4)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--run", default="A_sym_horiz_p90"); ap.add_argument("--which", default="final")
    ap.add_argument("--seed", type=int, default=3); a = ap.parse_args()
    rd = ROOT / "runs" / a.run
    cfg = yaml.safe_load((rd / "run_config.yaml").read_text(encoding="utf-8"))
    model = load_policy(rd / f"policy_{a.which}.zip", cfg["training"]["algorithm"])
    cases = [
        ("const carry (dx .34, dz .10)", [0.34, 0.0, 0.10, 0.0, 1.0], {}),
        ("const carry, no cube", [0.34, 0.0, 0.10, 0.0, 1.0], {"drop_cube": True}),
        ("const carry, no vmax ramp", [0.34, 0.0, 0.10, 0.0, 1.0], {"no_ramp": True}),
        ("const carry, UNIFORM scale", [0.34, 0.0, 0.10, 0.0, 1.0], {"uniform": True}),
        ("const dx only, UNIFORM scale", [0.34, 0.0, 0.0, 0.0, 1.0], {"uniform": True}),
        ("const dx only (dz 0)", [0.34, 0.0, 0.0, 0.0, 1.0], {}),
        ("const slow (dx .15)", [0.15, 0.0, 0.0, 0.0, 1.0], {}),
        ("hold still (all 0)", [0.0, 0.0, 0.0, 0.0, 1.0], {}),
    ]
    print(f"seed {a.seed}: case | zosc_mm  lift_rev/s  first lift increments")
    for name, c, kw in cases:
        zo, lr, inc = trial(model, cfg, a.seed, c, **kw)
        print(f"  {name:30s} | {zo:6.3f}  {lr:8.2f}   {inc}")


if __name__ == "__main__":
    main()
