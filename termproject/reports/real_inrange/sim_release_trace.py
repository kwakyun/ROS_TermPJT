"""W7 step 3: 동결 정책 시뮬 놓기 궤적 (실물 미개방 6회의 시작 포즈, 고정 관측 편향).

tools.eval_grid.GridEnv(고정 물리 시작 + 고정 카메라 편향)를 그대로 쓰고, 매 스텝 정책 관측·참값을 기록한다.
기록: 손 안 추정 x(obs[11]), 참 큐브 x, 그립점 x/z, a_dx/a_dz/a_grip, est_inside, 시간.
요약: 첫 개방 시각, 개방 직전 추정 x·참 x·그립점, '놓기 구간'(쥔 상태·그립점 z<25 mm·추정 목표 25 mm 안·개방 전) 추정 x 분포.

실행 (termproject/):
  python3 reports/real_inrange/sim_release_trace.py --seeds 0 1 2 3 4 --out reports/real_inrange/sim
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import yaml

from pickplace.env import ROOT
from pickplace.evaluate import load_policy
from tools.eval_grid import GridEnv

# (W4 번호, 물리 x, y, 표시 yaw deg, 실물 관측 편향 x)
POSES = [
    (4, 0.281, 0.011, -4.0, 0.000),
    (5, 0.282, 0.011, -5.0, 0.008),
    (16, 0.284, 0.006, 45.0, 0.008),
    (20, 0.302, 0.035, 4.0, 0.008),
    (36, 0.275, -0.050, 2.0, 0.008),
    (40, 0.297, 0.028, 5.0, 0.008),
]


def run(model, env: GridEnv, x, y, yaw_deg, seed):
    env.set_start(x, y, np.radians(yaw_deg))
    obs, info = env.reset(seed=seed)
    tr = []
    done = False
    lifted_seen = False
    while not done:
        act, _ = model.predict(obs, deterministic=True)
        act = np.asarray(act, dtype=float)
        oc = env._obs_cache
        cube = env.cube_pos()
        lifted_seen |= bool(env.tracker.ever_lifted)
        tr.append({"t": env.steps * env.dt, "est_x": float(obs[11]), "est_y": float(obs[12]),
                   "true_x": float(cube[0]), "true_y": float(cube[1]), "true_z": float(cube[2]),
                   "gp_x": float(obs[6]), "gp_z": float(obs[8]), "margin_mm": float(obs[30]) * 25.0,
                   "inside": int(obs[31]), "grasped": int(oc["grasped_est"]), "closed_cmd": int(env.grip_closed_cmd),
                   "a_dx": float(act[0]), "a_dz": float(act[2]), "a_grip": float(act[4]),
                   "lifted": int(lifted_seen), "visible": int(oc["meas_xy"] is not None)})
        obs, _, term, trunc, info = env.step(act)
        done = term or trunc
    return tr, info


def summarize(tr, info, goal=(0.39, 0.0)):
    # 첫 개방: 들어 올린 뒤 닫힘 명령 상태에서 a_grip <= 0 으로 바뀐 스텝
    rel = next((i for i in range(1, len(tr)) if tr[i]["lifted"] and tr[i - 1]["closed_cmd"]
                and tr[i]["a_grip"] <= 0.0), None)
    zone = [r for r in tr[: rel if rel is not None else len(tr)]
            if r["grasped"] and r["gp_z"] < 0.025 and np.hypot(r["est_x"] - goal[0], r["est_y"] - goal[1]) <= 0.025]
    carry = [r for r in tr[: rel if rel is not None else len(tr)] if r["grasped"] and r["lifted"]]
    s = {"success": bool(info["is_success"]), "end_reason": info["end_reason"], "sim_time_s": round(info["sim_time"], 2),
         "final_margin_mm": round(info["goal_margin_m"] * 1000, 2)}
    if rel is not None:
        r = tr[rel]
        s.update(release_t=round(r["t"], 2), release_est_x=round(r["est_x"], 4), release_true_x=round(r["true_x"], 4),
                 release_gp_x=round(r["gp_x"], 4), release_gp_z_mm=round(r["gp_z"] * 1000, 1),
                 release_margin_mm=round(r["margin_mm"], 1), release_a_grip=round(r["a_grip"], 3))
    if zone:
        ex = [r["est_x"] for r in zone]
        s.update(zone_ticks=len(zone), zone_est_x=[round(min(ex), 4), round(float(np.median(ex)), 4), round(max(ex), 4)],
                 zone_est_minus_true_x_mm=round(float(np.median([(r["est_x"] - r["true_x"]) * 1000 for r in zone])), 2))
    if carry:
        s.update(carry_gp_x_max=round(max(r["gp_x"] for r in carry), 4),
                 carry_est_x_max=round(max(r["est_x"] for r in carry), 4),
                 carry_visible_frac=round(float(np.mean([r["visible"] for r in carry])), 3))
    return s


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="A_front_p25_h1")
    ap.add_argument("--which", default="final")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--bias-modes", nargs="+", default=["real", "zero"], help="real = 실물 회차 편향, zero = 0")
    ap.add_argument("--out", default="reports/real_inrange/sim")
    args = ap.parse_args()
    run_dir = ROOT / "runs" / args.run
    cfg = yaml.safe_load((run_dir / "run_config.yaml").read_text(encoding="utf-8"))
    model = load_policy(run_dir / f"policy_{args.which}.zip", cfg["training"]["algorithm"])
    out = ROOT / args.out
    (out / "traces").mkdir(parents=True, exist_ok=True)
    rows = []
    for mode in args.bias_modes:
        for num, x, y, yaw, bias in POSES:
            b = bias if mode == "real" else 0.0
            env = GridEnv(config=cfg, obs_bias_xy=(b, 0.0))
            for seed in args.seeds:
                tr, info = run(model, env, x, y, yaw, seed)
                s = {"num": num, "x": x, "y": y, "yaw_deg": yaw, "bias_x": b, "seed": seed, **summarize(tr, info)}
                rows.append(s)
                print(json.dumps(s, ensure_ascii=False), flush=True)
                with (out / "traces" / f"{num:02d}_b{int(b*1000)}_s{seed}.csv").open("w", newline="", encoding="utf-8") as f:
                    w = csv.DictWriter(f, fieldnames=list(tr[0].keys()))
                    w.writeheader(); w.writerows(tr)
            env.close()
    (out / "summary.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    keys = sorted({k for r in rows for k in r}, key=lambda k: next(i for i, r in enumerate(rows) if k in r))
    with (out / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(list(rows[0].keys()) + keys)))
        w.writeheader()
        for r in rows:
            w.writerow({k: (json.dumps(v) if isinstance(v, list) else v) for k, v in r.items()})


if __name__ == "__main__":
    main()
