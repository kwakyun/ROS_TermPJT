"""W7: 12/17 실물 '잡고도 미개방' 오프라인 진단 (읽기 전용, ROS·로봇 불필요).

tools.replay_real_log 는 runner.by_approach(front_tilt 블록)를 적용하지 않아 동결 front 정책 재생 충실도가 낮다.
여기서는 실물 러너와 같은 경로(select_runner_cfg + runner_ready_pose + RealRunnerAdapter)로 기록된
(t, q_meas, cube_obs) 를 개방 루프 재생하고, 정책이 실제로 본 관측(obs, 그립 재매핑 반영)을 틱마다 저장한다.

반사실(관측만 바꿔 같은 틱에서 정책 a_grip 재평가, 팔 궤적은 로그 그대로):
  shift   : 손 안 큐브 추정 x 를 dx 만큼 이동 (obs[11],[16],[19],[30],[31] 일관 재계산)
  fkhold  : 손 안 추정 xy = FK 그립점 + '첫 파지 직후 1 s 평균 오프셋' (카메라 갱신 무시 = 추정기 in-hand 고정)
  zshift  : 그립점·큐브 z 를 dz 만큼 이동 (obs[8],[13],[18]?,[21],[24])

실행 (termproject/):
  python3 reports/real_inrange/no_release_replay.py --out reports/real_inrange/replay
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
import yaml

from pickplace.controller import PolicyCore
from pickplace.env import DEFAULT_MODEL, ROOT
from pickplace.evaluate import load_policy
from pickplace.kinematics import GRIPPER_INDEX, JOINT_NAMES, ArmKinematics
from pickplace.observation import est_goal_margin
from real.policy_runner import RealRunnerAdapter, runner_ready_pose, select_runner_cfg

ACTION_KEYS = ("a_dx", "a_dy", "a_dz", "a_dyaw", "a_grip")
OBS_LABELS = (
    [f"q_{n}" for n in JOINT_NAMES] + ["gp_x", "gp_y", "gp_z", "gyaw_s2", "gyaw_c2",
                                       "cube_x", "cube_y", "cube_z", "cyaw_s4", "cyaw_c4",
                                       "cube-gp_x", "cube-gp_y", "cube-gp_z",
                                       "goal-cube_x", "goal-cube_y", "goal-cube_z",
                                       "goal-gp_x", "goal-gp_y", "goal-gp_z",
                                       "grasped", "closed_cmd", "time_frac", "align_grasp", "align_place",
                                       "margin_norm", "est_inside"]
)

NO_RELEASE = {  # W4 표 번호: 파일 스템 (범위 안 ✋)
    4: "20261217_171022_trial4", 5: "20261217_171405_trial5", 16: "20261217_181941_trial6",
    20: "20261217_183255_trial4", 36: "20261217_202931_trial3", 40: "20261217_204040_trial3",
}
SUCCESS = {  # 비교용 완전 성공 회차
    7: "20261217_172015_trial7", 15: "20261217_181841_trial5", 21: "20261217_184228_trial1",
    35: "20261217_202853_trial2", 41: "20261217_204124_trial4", 6: "20261217_171733_trial6",
}
OFFSET_M = {4: 0.0, 30: 0.004}  # 그 밖은 +8 mm (W4 §1)


def load_stack(real_cfg: Path, run: str, which: str):
    rcfg = yaml.safe_load(real_cfg.read_text(encoding="utf-8"))
    run_dir = ROOT / "runs" / run
    cfg = yaml.safe_load((run_dir / "run_config.yaml").read_text(encoding="utf-8"))
    rn = select_runner_cfg(rcfg["runner"], cfg)
    c = cfg["control"]
    kin = ArmKinematics(DEFAULT_MODEL, iterations=c["ik_iterations"], damping=c["ik_damping"],
                        orientation_weight=c["ik_orientation_weight"])
    model = load_policy(run_dir / f"policy_{which}.zip", cfg["training"]["algorithm"])
    return cfg, rn, kin, model


def obs_with_cube(o: np.ndarray, cube_xy=None, dz: float = 0.0, goal_xy=(0.39, 0.0),
                  cube_half=0.0125, goal_half=0.025) -> np.ndarray:
    """정책 관측에서 큐브 xy(와 z 이동)만 바꾸고 파생 항목을 일관되게 다시 계산."""
    o = np.array(o, dtype=np.float32, copy=True)
    if dz:
        o[8] += dz; o[13] += dz
        o[21] -= dz; o[24] -= dz  # goal-cube z, goal-gp z
    if cube_xy is not None:
        o[11], o[12] = cube_xy
    o[16] = o[11] - o[6]; o[17] = o[12] - o[7]
    o[19] = goal_xy[0] - o[11]; o[20] = goal_xy[1] - o[12]
    th = math.atan2(float(o[14]), float(o[15])) / 4.0
    m = est_goal_margin(np.array([o[11], o[12]]), th, np.array(goal_xy), cube_half, goal_half)
    o[30] = np.clip(m / goal_half, -2.0, 1.0)
    o[31] = float(m >= 0.001)
    return o


def replay(csv_path: Path, cfg, rn, kin, model):
    core = PolicyCore(cfg, kin, model)
    adapter = RealRunnerAdapter(core, kin, runner_ready_pose(cfg, kin, rn), rn)
    rows = list(csv.DictReader(csv_path.open(encoding="utf-8")))
    recs = []
    for r in rows:
        q = np.array([float(r["q_" + n]) for n in JOINT_NAMES])
        vis = int(r["cube_visible"])
        xy = np.array([float(r["cube_x"]), float(r["cube_y"])]) if vis else None
        yaw = float(r["cube_yaw"]) if vis else None
        if r.get("recovery_state", "POLICY") != "POLICY":
            recs.append(None)
            continue
        cmd, tgt, act, info, meta = adapter.step(float(r["t"]), q, xy, yaw)
        if "obs" not in info:  # post_place 자동 복귀 궤적 틱(정책 미호출)
            recs.append(None)
            continue
        obs = np.asarray(info["obs"], dtype=np.float32)
        log_a = np.array([float(r[k]) for k in ACTION_KEYS])
        recs.append({
            "t": float(r["t"]), "row": r, "obs": obs, "rep_a": np.asarray(act, float),
            "rep_policy_grip": float(meta.get("policy_a_grip", act[4])),
            "log_a": log_a, "log_policy_grip": float(r.get("policy_a_grip") or r["a_grip"]),
            "rep_est": np.asarray(info["cube_est"], float),
            "log_est": np.array([float(r["est_x"]), float(r["est_y"]), float(r["est_z"])]),
            "gp": kin.fk(q)["grasp_point"], "q": q, "vis": vis, "cxy": xy,
            "grasped": bool(info["grasped_est"]), "latched": bool(meta["release_latched"]),
        })
    return rows, recs


def predict_grip(model, o) -> float:
    a, _ = model.predict(o, deterministic=True)
    return float(np.asarray(a)[4])


def analyse(num: int, stem: str, cfg, rn, kin, model, out_dir: Path, offset: float) -> dict:
    rows, recs = replay(ROOT / "logs/real" / f"{stem}.csv", cfg, rn, kin, model)
    goal = np.array(cfg["task"]["goal"]["center_xy"], float)
    pol = [x for x in recs if x is not None]
    pg_diff = np.array([abs(x["rep_policy_grip"] - x["log_policy_grip"]) for x in pol])
    a_diff = np.array([np.max(np.abs(x["rep_a"] - x["log_a"])) for x in pol])
    est_diff = np.array([np.max(np.abs(x["rep_est"][:2] - x["log_est"][:2])) for x in pol])
    thr = float(rn["release_open_thresh"])
    # 첫 파지(그립 재매핑 obs[5]==target 또는 grasped) 시각과 FK 고정 오프셋
    g_idx = [i for i, x in enumerate(recs) if x is not None and x["grasped"]]
    t_grasp = recs[g_idx[0]]["t"] if g_idx else None
    off_fk = None
    if g_idx:
        win = [recs[i] for i in g_idx if recs[i]["t"] <= t_grasp + 1.0]
        off_fk = np.mean([w["rep_est"][:2] - w["gp"][:2] for w in win], axis=0)
    # 놓기 구간: 쥔 상태, 그립점 z<25 mm, 추정이 목표 25 mm 안, 래치 전
    zone = [x for x in pol if x["grasped"] and not x["latched"] and x["gp"][2] < 0.025
            and np.linalg.norm(x["rep_est"][:2] - goal) <= 0.025]
    out_rows = []
    for x in pol:
        o = x["obs"]
        cf = {}
        if x["grasped"] and not x["latched"]:
            for dx_mm in (-10, -20, -30):
                cf[f"grip_dx{dx_mm}"] = predict_grip(model, obs_with_cube(o, (o[11] + dx_mm / 1000, o[12])))
            cf["grip_goalc"] = predict_grip(model, obs_with_cube(o, tuple(goal)))
            if off_fk is not None:
                fxy = x["gp"][:2] + off_fk
                cf["grip_fkhold"] = predict_grip(model, obs_with_cube(o, (fxy[0], fxy[1])))
                cf["fkhold_x"] = float(fxy[0])
        out_rows.append({
            "t": x["t"], "vis": x["vis"], "cube_x": "" if x["cxy"] is None else round(float(x["cxy"][0]), 5),
            "est_x": round(float(o[11]), 5), "est_y": round(float(o[12]), 5), "est_z": round(float(o[13]), 5),
            "gp_x": round(float(x["gp"][0]), 5), "gp_y": round(float(x["gp"][1]), 5), "gp_z": round(float(x["gp"][2]), 5),
            "est_minus_gp_x": round(float(o[11] - x["gp"][0]), 5),
            "margin_mm": round(float(o[30]) * 25.0, 2), "est_inside": int(o[31]),
            "grasped": int(x["grasped"]), "latched": int(x["latched"]), "q_grip_obs": round(float(o[5]), 3),
            "rep_a_dx": round(float(x["rep_a"][0]), 3), "rep_a_dz": round(float(x["rep_a"][2]), 3),
            "rep_policy_grip": round(x["rep_policy_grip"], 3), "log_policy_grip": round(x["log_policy_grip"], 3),
            **{k: round(v, 4) for k, v in cf.items()},
        })
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / f"{num:02d}_{stem}_obs.csv").open("w", newline="", encoding="utf-8") as f:
        keys = sorted({k for r in out_rows for k in r}, key=lambda k: list(out_rows[-1].keys()).index(k)
                      if k in out_rows[-1] else 999)
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(list(out_rows[0].keys()) + keys)))
        w.writeheader(); w.writerows(out_rows)

    def zstat(key, rows_):
        v = [r[key] for r in rows_ if key in r and r[key] != ""]
        return None if not v else (round(float(np.min(v)), 4), round(float(np.median(v)), 4), round(float(np.max(v)), 4))

    zrows = [r for r in out_rows if r["grasped"] and not r["latched"] and r["gp_z"] < 0.025
             and math.hypot(r["est_x"] - goal[0], r["est_y"] - goal[1]) <= 0.025]
    cf_open = {k: int(sum(1 for r in zrows if r.get(k, 1.0) <= thr))
               for k in ("rep_policy_grip", "grip_dx-10", "grip_dx-20", "grip_dx-30", "grip_goalc", "grip_fkhold")}
    # 대표 틱: 놓기 구간에서 그립점 z 최저
    rep_tick = min(zrows, key=lambda r: r["gp_z"]) if zrows else None
    rep_obs = None
    if rep_tick is not None:
        xr = next(x for x in pol if x["t"] == rep_tick["t"])
        rep_obs = {lab: round(float(v), 4) for lab, v in zip(OBS_LABELS, xr["obs"])}
        sweep = []
        for dx_mm in range(0, -41, -2):
            o2 = obs_with_cube(xr["obs"], (xr["obs"][11] + dx_mm / 1000, xr["obs"][12]))
            sweep.append((dx_mm, round(float(o2[11]), 4), round(float(o2[30]) * 25, 1), int(o2[31]),
                          round(predict_grip(model, o2), 3)))
        zsweep = []
        for dz_mm in (-10, -5, 0, 5, 10, 20):
            zsweep.append((dz_mm, round(predict_grip(model, obs_with_cube(xr["obs"], None, dz_mm / 1000)), 3)))
    summary = {
        "num": num, "stem": stem, "offset_m": offset, "n_policy_ticks": len(pol),
        "parity": {"policy_grip_absdiff_max": round(float(pg_diff.max()), 4),
                   "policy_grip_absdiff_p95": round(float(np.percentile(pg_diff, 95)), 4),
                   "action_absdiff_max": round(float(a_diff.max()), 4),
                   "action_absdiff_median": round(float(np.median(a_diff)), 5),
                   "est_xy_absdiff_max_m": round(float(est_diff.max()), 5)},
        "t_grasp": t_grasp, "fk_hold_offset_m": None if off_fk is None else [round(float(v), 4) for v in off_fk],
        "zone_ticks": len(zrows),
        "zone_est_x": zstat("est_x", zrows), "zone_gp_x": zstat("gp_x", zrows),
        "zone_est_minus_gp_x": zstat("est_minus_gp_x", zrows), "zone_margin_mm": zstat("margin_mm", zrows),
        "zone_est_inside_frac": None if not zrows else round(float(np.mean([r["est_inside"] for r in zrows])), 3),
        "zone_policy_grip": zstat("rep_policy_grip", zrows), "zone_fkhold_x": zstat("fkhold_x", zrows),
        "zone_open_ticks(policy<=thr)": cf_open,
        "first_latch_t": next((r["t"] for r in out_rows if r["latched"]), None),
        "rep_tick_t": None if rep_tick is None else rep_tick["t"], "rep_obs": rep_obs,
        "rep_sweep_dx(dx_mm,est_x,margin_mm,inside,a_grip)": sweep if rep_tick else None,
        "rep_sweep_dz(dz_mm,a_grip)": zsweep if rep_tick else None,
    }
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="real/config/real.yaml")
    ap.add_argument("--run", default="A_front_p25_h1")
    ap.add_argument("--which", default="final")
    ap.add_argument("--out", default="reports/real_inrange/replay")
    args = ap.parse_args()
    cfg, rn, kin, model = load_stack(ROOT / args.config, args.run, args.which)
    out = ROOT / args.out
    res = {"release_open_thresh": rn["release_open_thresh"], "open_hold_goal_r_m": rn["open_hold_goal_r_m"],
           "open_hold_max_z_m": rn["open_hold_max_z_m"], "no_release": [], "success": []}
    for group, table in (("no_release", NO_RELEASE), ("success", SUCCESS)):
        for num, stem in table.items():
            s = analyse(num, stem, cfg, rn, kin, model, out, OFFSET_M.get(num, 0.008))
            res[group].append(s)
            print(json.dumps({k: v for k, v in s.items() if k != "rep_obs"}, ensure_ascii=False))
    (out / "summary.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print("saved", out / "summary.json")


if __name__ == "__main__":
    main()
