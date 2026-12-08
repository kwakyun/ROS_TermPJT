"""W9b: 12/07 실물 R1 8회차를 시뮬에서 같은 정책·러너 설정·큐브 자세로 재현해 서보 프리셋(dynamics on / 띠만)을 판정.

정책: A_sym_v8 best (12/07 전 회차). 러너 설정: docs/22 §4·§6 과 git 383f48b(make_r1_configs BLOCKS, real.yaml)로 재구성.
  ADAPTER_ALL_OFF 위에 그 회차에 켜져 있던 키만 켠다. 12/07 이후 생긴 키(recenter, roll window, release latch, smooth,
  jaw offset, trim_max_by_joint 등)는 끈다.
큐브: 로그 첫 가시 행의 (cube_x, cube_y, cube_yaw). Jetson: 50 Hz 틱(12/07 joints.yaml).
지표: 실물 로그와 시뮬 trace 가 같은 열 이름이라 같은 함수(metrics)로 계산한다. 시뮬은 실제 큐브 이동(truth)도 함께 낸다.

  python reports/real_fit_eval/lab_replay.py --suites real_fit real_fit_db occ_real --seeds 0 1 2 3 4 --workers 2
"""
from __future__ import annotations

import argparse
import concurrent.futures
import csv
import sys
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import tools.sim_faults as _sf  # noqa: E402
from reports.jitter_fix.eval_faults import SUITES, jetson_spec  # noqa: E402

LOG = ROOT / "logs" / "real"
_OFF = dict(_sf.ADAPTER_ALL_OFF)
_COMMON = {"gripper_offset_rad": 0.07, "freeze_vision_max_z_m": 0.055, "floor_anti_windup_z_m": 0.012,
           "grasp_jaw_contact_offset_m": 0.0, "approach_guard_z_slew_m": 0.0, "approach_guard_xy_m": 0.008,
           "approach_guard_rearm_xy_m": 0.008, "trim_deadzone_rad": 0.002, "max_retries": 3,
           "grasp_hold_squeeze_rad": 10.0}          # squeeze/clamp 는 C#4 부터 (그 전에는 clamp 없음)


def _trim(ki, mx):
    return {"trim_ki": ki, "trim_max_rad": mx, "trim_max_by_joint": {"shoulder_lift": mx}}


_A = {**_trim(0.0, 0.14)}
_B1 = {**_trim(4.5, 0.14), "freeze_vision_dist_m": 0.045, "close_hold_q_rad": 0.16}
_B2 = {**_B1, **_trim(4.5, 0.06), "gripper_open_boost_rad": 0.06}
_C1 = {**_B2, **_trim(4.5, 0.10), "recovery_enabled": True, "approach_guard_z_m": 0.042}
_C2 = {**_C1, "approach_guard_z_m": 0.055}
_C3 = {**_C2, "grasp_obs_remap_enabled": True}
_C4 = {**_C3, "grasp_hold_squeeze_rad": 0.04}
TRIALS = {   # docs/22 §4 순서
    "R1-A#1": ("20261207_211051_trial1.csv", _A),
    "R1-A#2": ("20261207_211216_trial2.csv", _A),
    "R1-B#1": ("20261207_211449_trial1.csv", _B1),
    "R1-B#2": ("20261207_212325_trial1.csv", _B2),
    "R1-C#1": ("20261207_213600_trial1.csv", _C1),
    "R1-C#2": ("20261207_214253_trial1.csv", _C2),
    "R1-C#3": ("20261207_215300_trial1.csv", _C3),
    "R1-C#4": ("20261207_220050_trial1.csv", _C4),
}
J = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
_KIN = None


def _kin():
    global _KIN
    if _KIN is None:
        from pickplace.env import DEFAULT_MODEL
        from pickplace.kinematics import ArmKinematics
        _KIN = ArmKinematics(DEFAULT_MODEL)
    return _KIN


def _f(x, d=float("nan")):
    try:
        return float(x)
    except (TypeError, ValueError):
        return d


def metrics(rows: list[dict]) -> dict:
    """실물 로그·시뮬 trace 공용 지표 (같은 열 이름). gp = FK(측정 q)."""
    kin = _kin()
    q = np.array([[_f(r[f"q_{j}"]) for j in J] for r in rows])
    gp = np.array([kin.fk(qq)["grasp_point"] for qq in q]) * 1000.0
    ag = np.array([_f(r["a_grip"]) for r in rows])
    qg = q[:, 5]
    t = np.array([_f(r["t"]) for r in rows])
    t = t - t[0]
    dt = float(np.median(np.diff(t))) if len(t) > 1 else 0.05
    closed = ag > 0.0
    i_close = int(np.argmax(closed)) if closed.any() else None
    # 파지: 닫힘 명령 중 q_grip ≥ grasp_detect_rad(A_sym_v8 −0.05) 가 1.5 s 이상.
    #   빈 닫힘은 실물·시뮬 모두 −0.08 부근에서 멈춘다. 큐브를 물면 실물 0.172, 시뮬 ≈0.08 (닫힘 과도 0.85 s 는 1.5 s 로 배제)
    hold = closed & (qg >= -0.05)
    run = best = 0
    for h in hold:
        run = run + 1 if h else 0
        best = max(best, run)
    grasped = best * dt >= 1.5
    pre = slice(0, i_close if i_close is not None else len(rows))
    gz_pre_min = float(np.min(gp[pre, 2])) if len(gp[pre]) else float("nan")
    # 하강 정지 높이: 닫힘 전 마지막 2 s 의 gp_z 중앙값 (닫힘이 없으면 마지막 2 s)
    k = max(1, int(round(2.0 / dt)))
    seg = gp[max(0, (i_close or len(rows)) - k):(i_close or len(rows)), 2]
    stall_z = float(np.median(seg)) if len(seg) else float("nan")
    lift_mm = float(np.max(gp[hold, 2]) - gp[hold, 2][0]) if hold.any() else 0.0
    est = np.array([[_f(r["est_x"]), _f(r["est_y"]), _f(r["est_z"])] for r in rows])
    carry_x = float(np.nanmax(est[hold, 0])) * 1000.0 if hold.any() else float("nan")
    vis = np.array([int(_f(r["cube_visible"], 0)) == 1 for r in rows])
    cxy = np.array([[_f(r["cube_x"]), _f(r["cube_y"])] for r in rows])
    push_vis = float("nan")
    if vis.sum() >= 6:
        v = cxy[vis]
        c0 = np.median(v[:5], axis=0)
        pre_v = cxy[pre][vis[pre]] if i_close is not None else v
        if len(pre_v):
            push_vis = float(np.max(np.linalg.norm(pre_v - c0, axis=1))) * 1000.0
    rec = int(max(_f(r.get("recovery_count", 0), 0) for r in rows))
    n_close = int(np.sum(np.diff(closed.astype(int)) == 1) + (1 if closed[0] else 0))
    if not closed.any():
        cls = "no_close"
    elif not grasped:
        cls = "empty_close"
    elif lift_mm < 15.0:
        cls = "grasp_no_lift"
    elif not np.isfinite(carry_x) or carry_x < 370.0:
        cls = "lift"
    else:
        cls = "carry_to_goal"
    return {"class": cls, "t_close": round(float(t[i_close]), 2) if i_close is not None else None,
            "n_close": n_close, "z_close_mm": round(float(gp[i_close, 2]), 1) if i_close is not None else None,
            "gz_pre_min_mm": round(gz_pre_min, 1), "stall_z_mm": round(stall_z, 1),
            "grasped": bool(grasped), "hold_s": round(best * dt, 2), "lift_mm": round(lift_mm, 1),
            "carry_x_mm": round(carry_x, 1) if np.isfinite(carry_x) else None,
            "push_vis_mm": round(push_vis, 1) if np.isfinite(push_vis) else None, "recoveries": rec,
            "dur_s": round(float(t[-1]), 1)}


def start_of(log: Path):
    for r in csv.DictReader(log.open(encoding="utf-8")):
        if r["cube_visible"] in ("1", "True") and r["cube_x"] not in ("", None):
            return (float(r["cube_x"]), float(r["cube_y"]), float(r["cube_yaw"] or 0.0))
    raise ValueError(log)


def _run(task):
    name, suite, seed, jspec = task
    fn, over = TRIALS[name]
    adapter = {**_OFF, **_COMMON, **over}
    faults = dict(SUITES[suite]["faults"])
    js = jetson_spec(jspec)
    if js is not None:
        faults["jetson"] = js
    with tempfile.TemporaryDirectory() as td:
        tp = Path(td) / "t.csv"
        res = _sf.run_episode(run="A_sym_v8", which="best", faults=faults, adapter_cfg=adapter,
                              start=start_of(LOG / fn), seed=seed, trace_path=tp, use_recovery=True)
        rows = list(csv.DictReader(tp.open(encoding="utf-8")))
    m = metrics(rows)
    return {"trial": name, "suite": suite, "seed": seed, "jetson": jspec, **m,
            "sim_end": res["end_reason"], "sim_max_stage": res["max_stage"], "sim_push_true_mm": res["cube_push_mm"],
            "sim_success": res["success"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suites", nargs="+", default=["real_fit", "real_fit_db", "occ_real"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--jetson", default="tick")
    ap.add_argument("--trials", nargs="*", default=list(TRIALS))
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "lab_replay"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    real = []
    for name in a.trials:
        rows = list(csv.DictReader((LOG / TRIALS[name][0]).open(encoding="utf-8")))
        real.append({"trial": name, "suite": "REAL", "seed": None, "jetson": "real", **metrics(rows)})
        print("REAL", name, real[-1], flush=True)
    tasks = [(n, s, sd, a.jetson) for n in a.trials for s in a.suites for sd in a.seeds]
    with concurrent.futures.ProcessPoolExecutor(max_workers=a.workers) as ex:
        sim = list(ex.map(_run, tasks))
    allr = real + sim
    with (out / "episodes.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(dict.fromkeys(k for r in allr for k in r)))
        w.writeheader()
        w.writerows(allr)
    summ = {}
    for name in a.trials:
        rr = next(r for r in real if r["trial"] == name)
        summ[name] = {"REAL": {k: rr[k] for k in ("class", "z_close_mm", "stall_z_mm", "gz_pre_min_mm", "grasped", "lift_mm",
                                                  "carry_x_mm", "push_vis_mm", "recoveries", "t_close")}}
        for s in a.suites:
            xs = [r for r in sim if r["trial"] == name and r["suite"] == s]
            med = lambda k: (round(float(np.median([r[k] for r in xs if r[k] is not None])), 1)  # noqa: E731
                             if any(r[k] is not None for r in xs) else None)
            summ[name][s] = {"class": dict(Counter(r["class"] for r in xs)),
                             "class_match": sum(r["class"] == rr["class"] for r in xs),
                             "stall_z_mm_med": med("stall_z_mm"), "gz_pre_min_mm_med": med("gz_pre_min_mm"),
                             "grasped": sum(r["grasped"] for r in xs), "lift_mm_med": med("lift_mm"),
                             "push_vis_mm_med": med("push_vis_mm"), "push_true_mm_med": med("sim_push_true_mm"),
                             "t_close_med": med("t_close"), "z_close_mm_med": med("z_close_mm"), "end": dict(Counter(r["sim_end"] for r in xs))}
            print(f"{name} {s:12s} {summ[name][s]}", flush=True)
    (out / "summary.yaml").write_text(yaml.safe_dump(summ, allow_unicode=True, sort_keys=False), encoding="utf-8")


if __name__ == "__main__":
    main()
