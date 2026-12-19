"""W7 step 4: 손 안 큐브 카메라 판독 − FK 그립점 x 를 그립점 높이별로 비교 (12/17 실물, 읽기 전용).

쥔 상태(grasp_obs_remap=1 또는 grasped_est=1, 래치 전)이고 카메라가 큐브를 본 틱만 쓴다.
  raw    = cube_x(로그, 오프셋 포함) − 오프셋                → 2D 호모그래피 판독(기준 높이 = 큐브 윗면 25 mm)
  corr   = raw 에 러너와 같은 carry_parallax 재투영 적용(그립점 z > 15 mm 일 때만, 러너와 동일)
  d_raw  = raw − FK 그립점 x,  d_corr = corr − FK 그립점 x   [mm]
큐브가 손 안에서 고정돼 있으면 d_corr 는 높이와 무관한 상수여야 한다(조 접촉 기하).
출력: 높이 구간별 중앙값(회차 그룹: 미개방 ✋ / 완전 성공 ✔), 회차별 '첫 파지 1 s' 대비 '놓기 구간' 변화.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import yaml

from pickplace.env import DEFAULT_MODEL, ROOT
from pickplace.kinematics import JOINT_NAMES, ArmKinematics
from real.vision import reproject_parallax

NO_RELEASE = {4: "171022_trial4", 5: "171405_trial5", 16: "181941_trial6", 20: "183255_trial4",
              36: "202931_trial3", 40: "204040_trial3"}
SUCCESS = {6: "171733_trial6", 7: "172015_trial7", 8: "172350_trial8", 9: "172557_trial9", 10: "172903_trial10",
           11: "181403_trial1", 12: "181447_trial2", 13: "181617_trial3", 15: "181841_trial5", 17: "183030_trial1",
           21: "184228_trial1", 30: "194137_trial1", 35: "202853_trial2", 41: "204124_trial4"}
OFFSET = {4: 0.0, 30: 0.004}
BINS = [(-0.01, 0.015), (0.015, 0.025), (0.025, 0.040), (0.040, 0.070)]
GOAL = np.array([0.39, 0.0])

cfg = yaml.safe_load((ROOT / "runs/A_front_p25_h1/run_config.yaml").read_text(encoding="utf-8"))
c = cfg["control"]
kin = ArmKinematics(DEFAULT_MODEL, iterations=c["ik_iterations"], damping=c["ik_damping"],
                    orientation_weight=c["ik_orientation_weight"])
H = yaml.safe_load((ROOT / "real/config/homography.yaml").read_text(encoding="utf-8"))
CAM_H, NADIR = float(H["camera_height_m"]), np.asarray(H["camera_nadir_xy"], float)[:2]
SURF, HALF = float(cfg["task"]["surface_z_m"]), float(cfg["task"]["cube_half_size_m"])


def trial(num, stem):
    off = OFFSET.get(num, 0.008)
    rows = list(csv.DictReader((ROOT / "logs/real" / f"20261217_{stem}.csv").open(encoding="utf-8")))
    out = []
    for r in rows:
        held = (int(r.get("grasp_obs_remap") or 0) == 1 or int(float(r["grasped_est"])) == 1) \
            and int(r.get("release_latched") or 0) == 0
        if not held or not int(r["cube_visible"]):
            continue
        q = np.array([float(r["q_" + n]) for n in JOINT_NAMES])
        gp = kin.fk(q)["grasp_point"]
        xy_obs = np.array([float(r["cube_x"]), float(r["cube_y"])])
        corr = xy_obs.copy()
        if gp[2] > 0.015:
            corr = reproject_parallax(xy_obs, NADIR, CAM_H, 0.025, float(gp[2]) - SURF + HALF)
        est = np.array([float(r["est_x"]), float(r["est_y"])])
        out.append({"t": float(r["t"]), "gp_x": gp[0], "gp_z": gp[2],
                    "d_raw": (xy_obs[0] - off - gp[0]) * 1000, "d_corr": (corr[0] - off - gp[0]) * 1000,
                    "d_est": (est[0] - off - gp[0]) * 1000,
                    "est_real_x": est[0] - off, "near_goal": float(np.linalg.norm(est - GOAL)) <= 0.035})
    return out


def binstats(recs, key):
    res = {}
    for lo, hi in BINS:
        v = [r[key] for r in recs if lo <= r["gp_z"] < hi]
        res[f"{lo*1000:.0f}-{hi*1000:.0f}mm"] = None if not v else [len(v), round(float(np.median(v)), 1)]
    return res


def main():
    report = {"camera_height_m": CAM_H, "nadir_xy": NADIR.tolist(), "groups": {}, "per_trial": {}}
    for gname, table in (("no_release", NO_RELEASE), ("success", SUCCESS)):
        allrecs = []
        for num, stem in table.items():
            recs = trial(num, stem)
            allrecs += recs
            if not recs:
                continue
            t0 = recs[0]["t"]
            early = [r for r in recs if r["t"] <= t0 + 1.0]
            low_goal = [r for r in recs if r["gp_z"] < 0.025 and r["near_goal"]]
            report["per_trial"][f"{gname}#{num}"] = {
                "early_d_corr_med": round(float(np.median([r["d_corr"] for r in early])), 1),
                "early_gp_z_med_mm": round(float(np.median([r["gp_z"] for r in early])) * 1000, 1),
                "lowgoal_n": len(low_goal),
                "lowgoal_d_corr_med": None if not low_goal else round(float(np.median([r["d_corr"] for r in low_goal])), 1),
                "lowgoal_gp_x_med": None if not low_goal else round(float(np.median([r["gp_x"] for r in low_goal])), 4),
                "lowgoal_est_real_x_max": None if not low_goal else round(max(r["est_real_x"] for r in low_goal), 4),
                "by_z_d_corr": binstats(recs, "d_corr"),
            }
        report["groups"][gname] = {"d_raw": binstats(allrecs, "d_raw"), "d_corr": binstats(allrecs, "d_corr"),
                                   "d_est": binstats(allrecs, "d_est"),
                                   "near_goal_only_d_corr": binstats([r for r in allrecs if r["near_goal"]], "d_corr")}
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "reports/real_inrange/inhand_bias_vs_z.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(report["groups"], ensure_ascii=False, indent=1))
    for k, v in report["per_trial"].items():
        print(k, {kk: vv for kk, vv in v.items() if kk != "by_z_d_corr"})


if __name__ == "__main__":
    main()
