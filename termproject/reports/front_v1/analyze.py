"""[W4 / G3] 앞쪽 비스듬 접근 정책 평가 보조 지표.

  yaw   : pickplace.evaluate 결과(eval_<tag>/episodes_*.csv)로 시작 yaw(±45° 접음) 구간별 성공률
  drag  : 110회 궤적(tools.release_repro.run_episode, run_config 그대로 — close_hold 포함)에
          tools.drag_analysis.episode_metrics 를 적용 (W3 정의: drag_perp_mm = 닫힘축 수직 성분)
          + 들기 전 로봇 접촉 중 큐브 이동 경로(prelift_contact_mm), 그중 닫기 명령 전(pre_close_contact_mm)
  vis   : 천장 카메라(top_view) 렌더 가시율 = 큐브 픽셀 / 팔을 치운 같은 장면의 큐브 픽셀 (W2 Rig.visibility 와 같은 방식)
          창: 제어점-큐브 수평거리 < 80 mm 가 된 뒤 ~ 첫 닫기 명령 (접근 중), 그리고 첫 닫기 명령 직전 스텝(접근 직전)

  python reports/front_v1/analyze.py yaw  --run A_front_v1 --tag nominal_final
  python reports/front_v1/analyze.py drag --run A_front_v1 --which final [--procs 3]
  python reports/front_v1/analyze.py vis  --run A_front_v1 --which final [--seeds ...]
결과: reports/front_v1/<run>_<which>_{yaw,drag,vis}.{csv,json}
궤적 캐시는 W3 캐시(agent/plan24/cache_w3)를 쓰지 않는다(다른 run 결과가 섞이지 않게 매번 새로 실행).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
OUT = ROOT / "reports" / "front_v1"
BINS = [(0, 15), (15, 30), (30, 40), (40, 45.001)]


def fold45(deg: float) -> float:
    return abs((deg + 45.0) % 90.0 - 45.0)


def write_csv(path: Path, rows: list[dict]) -> None:
    keys = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


# ------------------------------------------------------------------ yaw
def cmd_yaw(run: str, tag: str) -> dict:
    d = ROOT / "runs" / run / f"eval_{tag}"
    rows = []
    for name in ("official", "extra"):
        p = d / f"episodes_{name}.csv"
        if p.exists():
            rows += list(csv.DictReader(p.open(encoding="utf-8")))
    res = {"run": run, "tag": tag, "n": len(rows), "success": sum(r["success"] == "True" for r in rows), "bins": {}}
    reasons = {}
    for r in rows:
        reasons[r["end_reason"]] = reasons.get(r["end_reason"], 0) + 1
    res["end_reasons"] = reasons
    for lo, hi in BINS:
        sub = [r for r in rows if lo <= fold45(float(r["start_yaw_deg"])) < hi]
        ok = sum(r["success"] == "True" for r in sub)
        res["bins"][f"{lo}-{int(hi)}"] = {"n": len(sub), "ok": ok, "rate": ok / len(sub) if sub else float("nan"),
                                          "fail": [(int(r["seed"]), r["end_reason"]) for r in sub if r["success"] != "True"]}
    (OUT / f"{run}_{tag}_yaw.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(res, indent=1, ensure_ascii=False))
    return res


# ------------------------------------------------------------------ drag
_G: dict = {}


def _init(run, which):
    import torch
    torch.set_num_threads(1)
    from pickplace.env import PickPlaceEnv
    from tools.release_repro import load_run
    _G["cfg"], _G["model"] = load_run(run, which)
    _G["env"] = PickPlaceEnv(config=_G["cfg"])


def _drag_job(seed):
    from tools.drag_analysis import episode_metrics
    from tools.release_repro import run_episode
    env = _G["env"]
    summ, rows = run_episode(_G["model"], env, seed)
    m = episode_metrics(summ, rows, env.dt)
    L = next((i for i, r in enumerate(rows) if r["stage"] >= 2), len(rows) - 1)
    c = next((i for i, r in enumerate(rows) if r["a_grip_applied"] > 0), L)
    cube = np.array([[r["cube_x"], r["cube_y"]] for r in rows])
    step = np.r_[0.0, np.linalg.norm(np.diff(cube, axis=0), axis=1)]
    cont = np.array([r["robot"] and r["floor"] for r in rows], bool)
    m["prelift_contact_mm"] = float(step[:L + 1][cont[:L + 1]].sum() * 1000)
    m["pre_close_contact_mm"] = float(step[:c + 1][cont[:c + 1]].sum() * 1000)
    m["close_hold_steps"] = summ["close_hold_steps"]
    return m


def cmd_drag(run: str, which: str, procs: int, n_extra: int) -> dict:
    from tools.release_repro import episode_seeds, load_run
    cfg, _ = load_run(run, which)
    seeds = episode_seeds(cfg, False)[:10 + n_extra]
    with Pool(procs, initializer=_init, initargs=(run, which)) as pool:
        R = pool.map(_drag_job, seeds, chunksize=1)
    write_csv(OUT / f"{run}_{which}_drag.csv", R)
    keys = ["drag_perp_mm", "drag_axis_mm", "drag_mm", "gp_drag_mm", "close_move_mm", "pre_push_mm",
            "prelift_contact_mm", "pre_close_contact_mm", "lift_delay_s", "close_s"]
    summ = {"run": run, "which": which, "n": len(R), "success": int(sum(r["success"] for r in R))}
    for k in keys:
        v = np.array([r[k] for r in R], float)
        v = v[np.isfinite(v)]
        summ[k] = {"mean": float(v.mean()), "p90": float(np.percentile(v, 90)), "max": float(v.max()), "n": int(len(v))}
    (OUT / f"{run}_{which}_drag.json").write_text(json.dumps(summ, indent=1), encoding="utf-8")
    print(json.dumps(summ, indent=1))
    return summ


# ------------------------------------------------------------------ vis
def _vis_job(seed):
    import cv2
    import mujoco
    from pickplace.kinematics import GRIPPER_INDEX
    env, model = _G["env"], _G["model"]
    m = env.model
    vd = mujoco.MjData(m)
    if "renderer" not in _G:
        _G["renderer"] = mujoco.Renderer(m, height=480, width=640)
    ren = _G["renderer"]

    def pix(data):
        ren.update_scene(data, camera="top_view")
        img = cv2.cvtColor(ren.render(), cv2.COLOR_RGB2HSV)
        return int(cv2.inRange(img, np.array([40, 80, 60]), np.array([85, 255, 255])).sum() // 255)

    def vis():
        vd.qpos[:] = env.data.qpos
        mujoco.mj_forward(m, vd)
        n = pix(vd)
        qa = vd.qpos[env.jq].copy()
        qa[1] = -1.2
        vd.qpos[env.jq] = qa
        mujoco.mj_forward(m, vd)
        return 100.0 * n / max(pix(vd), 1)

    obs, info = env.reset(seed=seed)
    vals, pre_close, started, done = [], None, False, False
    while not done:
        a, _ = model.predict(obs, deterministic=True)
        gp = env.kin.fk(env.joint_q())["grasp_point"]
        d = float(np.linalg.norm(gp[:2] - env.cube_pos()[:2]))
        if a[4] > 0 and not started:
            break_now = True
        else:
            break_now = False
        if d < 0.08 and not break_now:
            vals.append(vis())
        if break_now:
            pre_close = vis()
            started = True
            break
        obs, _, te, tr, info = env.step(a)
        done = te or tr
    return {"seed": seed, "n_steps": len(vals), "vis_mean": float(np.mean(vals)) if vals else float("nan"),
            "vis_min": float(np.min(vals)) if vals else float("nan"),
            "frac_ge90": float(np.mean(np.array(vals) >= 90)) if vals else float("nan"),
            "vis_pre_close": pre_close if pre_close is not None else float("nan")}


def cmd_vis(run: str, which: str, seeds: list[int], procs: int) -> dict:
    with Pool(procs, initializer=_init, initargs=(run, which)) as pool:
        R = pool.map(_vis_job, seeds, chunksize=1)
    write_csv(OUT / f"{run}_{which}_vis.csv", R)
    summ = {"run": run, "which": which, "n": len(R)}
    for k in ("vis_mean", "vis_min", "frac_ge90", "vis_pre_close"):
        v = np.array([r[k] for r in R], float)
        v = v[np.isfinite(v)]
        summ[k] = {"mean": float(v.mean()), "min": float(v.min())} if len(v) else None
    (OUT / f"{run}_{which}_vis.json").write_text(json.dumps(summ, indent=1), encoding="utf-8")
    print(json.dumps(summ, indent=1))
    return summ


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["yaw", "drag", "vis"])
    ap.add_argument("--run", required=True)
    ap.add_argument("--which", default="final")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--procs", type=int, default=3)
    ap.add_argument("--extra", type=int, default=100)
    ap.add_argument("--seeds", type=int, nargs="*", default=list(range(10)) + list(range(1000, 1010)))
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.cmd == "yaw":
        cmd_yaw(a.run, a.tag or f"nominal_{a.which}")
    elif a.cmd == "drag":
        cmd_drag(a.run, a.which, a.procs, a.extra)
    else:
        cmd_vis(a.run, a.which, a.seeds, a.procs)


if __name__ == "__main__":
    main()
