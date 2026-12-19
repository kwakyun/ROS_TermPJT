"""s17 붕괴 진단: 저장된(관측 정규화가 접힌) 정책의 폐루프 궤적에서 정책 행동과 시연 전문가 행동을 비교한다.

DAgger 와 같은 방식으로 정책이 방문한 상태마다 전문가(front_demo_action) 행동을 함께 계산한다(환경에는 정책 행동만 적용).
사용: python3 reports/scratch_x360/s17_diag/trace_probe.py --policy runs/.../policy_best.zip --tag s17_best --episodes 5
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

EXP = [
    "config/exp_A_front_v1.yaml", "config/exp_A_front_v1_r1.yaml", "config/exp_A_front_p25.yaml",
    "config/exp_A_front_p25_stage1.yaml", "config/exp_A_front_p25_scratch_x360.yaml",
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--episodes", type=int, default=5)
    ap.add_argument("--out", default="reports/scratch_x360/s17_diag")
    args = ap.parse_args()

    from stable_baselines3 import PPO

    from pickplace.env import PickPlaceEnv, load_config
    from pickplace.train import demo_expert

    cfg = load_config(*EXP)
    model = PPO.load(args.policy, device="cpu")
    env = PickPlaceEnv(config=cfg)
    env.set_curriculum(1.0)
    expert_fn, expert_init = demo_expert(env)
    eps = []
    for i in range(args.episodes):
        obs, _ = env.reset(seed=50000 + i)
        st = expert_init()
        done, n = False, 0
        pa, ea, stages, cube_z = [], [], [], []
        while not done:
            e = np.clip(expert_fn(env, st), -1.0, 1.0)
            a, _ = model.predict(obs, deterministic=True)
            obs, _, term, trunc, info = env.step(a)
            done = term or trunc
            pa.append(np.asarray(a, dtype=float))
            ea.append(np.asarray(e, dtype=float))
            stages.append(int(info["stage"]) if "stage" in info else -1)
            cube_z.append(float(info["cube_pos"][2]))
            n += 1
        pa, ea = np.array(pa), np.array(ea)
        g_dis = np.sign(pa[:, 4]) != np.sign(ea[:, 4])
        first_dis = int(np.argmax(g_dis)) if g_dis.any() else -1
        # 처음 50스텝·마지막 100스텝의 위치 명령 크기(정지/맴돌기 판단)
        eps.append({
            "seed": 50000 + i, "end_reason": info["end_reason"], "max_stage": int(info["max_stage"]), "steps": n,
            "mae_per_dim": np.abs(pa - ea).mean(axis=0).round(4).tolist(),
            "mae_first50": np.abs(pa[:50] - ea[:50]).mean(axis=0).round(4).tolist(),
            "grip_sign_disagree_frac": float(g_dis.mean()), "first_grip_disagree_step": first_dis,
            "policy_grip_first_close_step": int(np.argmax(pa[:, 4] < 0)) if (pa[:, 4] < 0).any() else -1,
            "expert_grip_first_close_step": int(np.argmax(ea[:, 4] < 0)) if (ea[:, 4] < 0).any() else -1,
            "policy_xyz_norm_last100": float(np.linalg.norm(pa[-100:, :3], axis=1).mean()),
            "expert_xyz_norm_last100": float(np.linalg.norm(ea[-100:, :3], axis=1).mean()),
            "policy_grip_mean_last100": float(pa[-100:, 4].mean()),
            "expert_grip_mean_last100": float(ea[-100:, 4].mean()),
            "start_xy": info["start_xy"], "final_cube_z": cube_z[-1],
        })
        print(json.dumps(eps[-1]), flush=True)
    env.close()
    Path(args.out, f"trace_{args.tag}.json").write_text(json.dumps(eps, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
