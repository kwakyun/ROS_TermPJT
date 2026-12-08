"""[진단] 시뮬 1회 에피소드를 스텝별로 기록해 파지 후 떨림(행동·관절 진동)을 분석한다.

실행: python -m tools.trace_sim_episode --run A_sym_horiz_p90 --which final --seed 3 --out reports/jitter_seed3
"""
from __future__ import annotations
import argparse, csv
from pathlib import Path
import numpy as np, yaml
from pickplace.env import ROOT, PickPlaceEnv
from pickplace.evaluate import load_policy
from pickplace.geometry import fold_quarter
from pickplace.kinematics import JOINT_NAMES

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="A_sym_horiz_p90"); ap.add_argument("--which", default="final")
    ap.add_argument("--seed", type=int, default=3); ap.add_argument("--out", default="reports/jitter_seed3")
    a = ap.parse_args()
    rd = ROOT / "runs" / a.run
    cfg = yaml.safe_load((rd / "run_config.yaml").read_text(encoding="utf-8"))
    model = load_policy(rd / f"policy_{a.which}.zip", cfg["training"]["algorithm"])
    env = PickPlaceEnv(config=cfg)
    obs, info = env.reset(seed=a.seed)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    path = out / f"{a.run}_{a.which}_seed{a.seed}.csv"
    rows = []; done = False
    while not done:
        act, _ = model.predict(obs, deterministic=True)
        obs, r, term, trunc, info = env.step(act)
        done = term or trunc
        q = env.joint_q(); f = env.kin.fk(q); c = env.cube_pos()
        rows.append([round(env.data.time, 3), *np.round(act, 4), *np.round(q, 4), *np.round(env.policy_target, 4),
                     *np.round(f["grasp_point"], 4), round(float(f["gripper_yaw"]), 4), *np.round(c, 4),
                     round(float(fold_quarter(env.cube_yaw())), 4), info.get("stage"), round(info["goal_margin_m"] * 1000, 2),
                     round(float(r), 4)])
    hdr = ["t", "a_dx", "a_dy", "a_dz", "a_dyaw", "a_grip", *[f"q_{n}" for n in JOINT_NAMES], *[f"tgt_{n}" for n in JOINT_NAMES],
           "gp_x", "gp_y", "gp_z", "grip_yaw", "cube_x", "cube_y", "cube_z", "cube_yaw_fold", "stage", "margin_mm", "reward"]
    with path.open("w", newline="") as fh:
        w = csv.writer(fh); w.writerow(hdr); w.writerows(rows)
    print(f"{path}  end={info['end_reason']}  t={env.data.time:.2f}  events={env.tracker.events}")

if __name__ == "__main__":
    main()
