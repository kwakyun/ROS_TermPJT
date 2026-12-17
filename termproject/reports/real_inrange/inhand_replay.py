"""W10: runner.inhand_height_mode none/hold/comp 개방 루프 충실 재생 비교 (읽기 전용, ROS·로봇 불필요).

W7 no_release_replay.replay(실물 러너와 같은 select_runner_cfg + RealRunnerAdapter 경로)를 그대로 쓰고
rn 설정만 inhand_height_mode 를 바꿔 12/17 미개방 6회 + 성공 6회를 재생한다. 팔 궤적은 로그 그대로이므로
'운반 중 정책이 무엇을 다르게 명령하는가'(a_dx)와 '판 근처 개방 판단이 나빠지지 않는가'만 볼 수 있다.

실행 (termproject/):
  python3 reports/real_inrange/inhand_replay.py --out reports/real_inrange/inhand_replay.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from no_release_replay import NO_RELEASE, SUCCESS, load_stack, replay  # noqa: E402

from pickplace.env import ROOT  # noqa: E402


def stats(v):
    v = np.asarray(v, float)
    if v.size == 0:
        return None
    return {"n": int(v.size), "min": round(float(v.min()), 4), "med": round(float(np.median(v)), 4),
            "max": round(float(v.max()), 4), "mean": round(float(v.mean()), 4)}


def summarize(recs, rn, goal, min_z):
    thr = float(rn["release_open_thresh"])
    pol = [x for x in recs if x is not None]
    carry = [x for x in pol if x["grasped"] and not x["latched"] and float(x["gp"][2]) > min_z]
    # 놓기 구간(W7 §2 정의): 쥔 상태, 그립점 z < 25 mm, 추정이 목표 25 mm 안, 래치 전
    zone = [x for x in pol if x["grasped"] and not x["latched"] and float(x["gp"][2]) < 0.025
            and np.linalg.norm(x["rep_est"][:2] - goal) <= 0.025]
    # 개방 = 쥔 상태에서 러너가 실제로 낸 a_grip <= 0 (래치·open_hold 경로 포함, 다음 틱 닫힘 명령 해제)
    opened = [x for x in pol if x["grasped"] and x["rep_a"][4] <= 0.0]
    fo = opened[0] if opened else None
    return {
        "carry_ticks": len(carry),
        "carry_est_minus_gp_x_mm": stats([1e3 * (x["rep_est"][0] - x["gp"][0]) for x in carry]),
        "carry_est_x": stats([x["rep_est"][0] for x in carry]),
        "carry_a_dx": stats([x["rep_a"][0] for x in carry]),
        "zone_ticks": len(zone),
        "zone_est_x": stats([x["rep_est"][0] for x in zone]),
        "zone_open_ticks": int(sum(1 for x in zone if x["rep_policy_grip"] <= thr)),
        "zone_grip": stats([x["rep_policy_grip"] for x in zone]),
        "open_t": None if fo is None else fo["t"],
        "open_est_x": None if fo is None else round(float(fo["rep_est"][0]), 4),
        "open_gp_z_mm": None if fo is None else round(1e3 * float(fo["gp"][2]), 1),
        "fid_policy_grip_p95": round(float(np.percentile(
            [abs(x["rep_policy_grip"] - x["log_policy_grip"]) for x in pol], 95)), 4),
    }


def _m(d, k):
    return None if d[k] is None else d[k]["med"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "real/config/real.yaml"))
    ap.add_argument("--run", default="A_front_p25_h1")
    ap.add_argument("--which", default="final")
    ap.add_argument("--out", default=str(ROOT / "reports/real_inrange/inhand_replay.json"))
    args = ap.parse_args()
    cfg, rn, kin, model = load_stack(Path(args.config), args.run, args.which)
    assert rn.get("inhand_height_mode") == "none", "real.yaml 기본값은 none 이어야 한다"
    goal = np.array(cfg["task"]["goal"]["center_xy"], float)
    min_z = float(rn["inhand_height_min_z_m"])
    modes = (("none", rn), ("hold", {**rn, "inhand_height_mode": "hold"}), ("comp", {**rn, "inhand_height_mode": "comp"}))
    res = {"min_z_m": min_z, "no_release": {}, "success": {}}
    for group, table in (("no_release", NO_RELEASE), ("success", SUCCESS)):
        for num, stem in sorted(table.items()):
            row = {}
            for tag, r in modes:
                _, recs = replay(ROOT / "logs/real" / f"{stem}.csv", cfg, r, kin, model)
                row[tag] = summarize(recs, r, goal, min_z)
            res[group][f"#{num}"] = {"stem": stem, **row}
            for tag in ("none", "hold", "comp"):
                d = row[tag]
                print(f"{group:10s} #{num:<3d} {tag:4s} carry {d['carry_ticks']:4d} est-gp x med {_m(d, 'carry_est_minus_gp_x_mm')} "
                      f"a_dx mean {d['carry_a_dx'] and d['carry_a_dx']['mean']} | zone {d['zone_ticks']} est_x med "
                      f"{_m(d, 'zone_est_x')} open {d['zone_open_ticks']} | open_t {d['open_t']} open_x {d['open_est_x']} "
                      f"open_z {d['open_gp_z_mm']} fid_p95 {d['fid_policy_grip_p95']}", flush=True)
    Path(args.out).write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
