"""W7: 가설 검증 — 시뮬 카메라에 '높이 의존 손 안 판독 편향'을 넣으면 실물 미개방이 재현되는가.

실물 12/17 (inhand_bias_vs_z.json): 쥔 큐브 판독 − FK 그립점 x 는 그립점 z<15 mm 에서 약 +3~+5 mm,
z>=25 mm 에서 약 −6~−8 mm (차이 약 9~13 mm). 여기서는 평가 전용 GridEnv 하위 클래스로
그립점 z>=25 mm 이면 측정 x 에 hb(기본 −0.010 m), 15~25 mm 는 선형, <15 mm 는 0 을 더한다(물리·판정은 참값).
학습 계약(env.py)은 바꾸지 않는다. 실물 회차 고정 편향(+8 mm 등)은 그대로 둔다.

실행 (termproject/): python3 reports/real_inrange/sim_height_bias.py --hb -0.010 --seeds 0 1 2 3 4
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sim_release_trace import POSES, run, summarize  # noqa: E402

from pickplace.env import ROOT  # noqa: E402
from pickplace.evaluate import load_policy  # noqa: E402
from tools.eval_grid import GridEnv  # noqa: E402


class HeightBiasEnv(GridEnv):
    def __init__(self, *a, height_bias_x: float = -0.010, **kw):
        self.height_bias_x = float(height_bias_x)
        super().__init__(*a, **kw)

    def _camera_measurement(self, grasp_point):
        xy, yaw = super()._camera_measurement(grasp_point)
        if xy is None or not self.grip_closed_cmd:
            return xy, yaw
        z = float(grasp_point[2])
        w = float(np.clip((z - 0.015) / 0.010, 0.0, 1.0))
        xy = np.asarray(xy, dtype=float).copy()
        xy[0] += w * self.height_bias_x
        return xy, yaw


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hb", type=float, default=-0.010)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--out", default="reports/real_inrange/sim_height_bias")
    args = ap.parse_args()
    run_dir = ROOT / "runs" / "A_front_p25_h1"
    cfg = yaml.safe_load((run_dir / "run_config.yaml").read_text(encoding="utf-8"))
    model = load_policy(run_dir / "policy_final.zip", cfg["training"]["algorithm"])
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for num, x, y, yaw, bias in POSES:
        env = HeightBiasEnv(config=cfg, obs_bias_xy=(bias, 0.0), height_bias_x=args.hb)
        for seed in args.seeds:
            tr, info = run(model, env, x, y, yaw, seed)
            s = {"num": num, "seed": seed, "hb": args.hb, "bias_x": bias, **summarize(tr, info)}
            lifted = [r for r in tr if r["lifted"]]
            opened = any(tr[i]["lifted"] and tr[i - 1]["closed_cmd"] and not tr[i]["closed_cmd"] for i in range(1, len(tr)))
            s["held_no_open"] = bool(lifted) and not opened
            low = [r for r in tr if r["grasped"] and r["gp_z"] < 0.015 and abs(r["est_x"] - 0.39) < 0.035]
            s["low_est_x_max"] = None if not low else round(max(r["est_x"] for r in low), 4)
            rows.append(s)
            print(json.dumps(s, ensure_ascii=False), flush=True)
        env.close()
    (out / f"summary_hb{int(round(args.hb * 1000))}.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
