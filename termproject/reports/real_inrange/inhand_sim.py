"""W10: 폐루프 시뮬(tools.sim_faults.run_episode = PolicyCore + RealRunnerAdapter 실물 경로)에서
runner.inhand_height_mode none/hold/comp × 높이 의존 손 안 판독 편향(inhand_height_bias_xy_m) 유무 비교.

- 정책: A_front_p25_h1 final (동결), 러너 설정: real.yaml front_tilt 블록 그대로(adapter_cfg 로 옵션 키만 바꿈), 복구 켬.
- 시작 포즈: W4/W7 미개방 6회 포즈(sim_release_trace.POSES)와 회차별 고정 판독 편향(+8 mm, #4 는 0).
- 결함: none = 고정 편향만, hb = 큐브가 들린 동안 그립점 z 15→25 mm 에서 판독 x 에 0→hb 선형 (W7 sim_height_bias 와 같은 모양).

실행 (termproject/):
  python3 reports/real_inrange/inhand_sim.py --seeds 0 1 2 3 4 --workers 3 --out reports/real_inrange/inhand_sim
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sim_release_trace import POSES  # noqa: E402

from pickplace.env import DEFAULT_MODEL, ROOT  # noqa: E402

RUN = "A_front_p25_h1"


def _job(job: dict) -> dict:
    from pickplace.kinematics import JOINT_NAMES, ArmKinematics
    from tools.sim_faults import run_episode
    num, x, y, yaw, bias = job["pose"]
    faults = {"name": job["fault"], "bias_xy_m": (bias if job["fixed_bias"] else 0.0, 0.0)}
    if job["hb"]:
        faults["inhand_height_bias_xy_m"] = (job["hb"], 0.0)
    trace = Path(job["out"]) / f"trace_{job['fault']}_{job['opt']}_{num}_s{job['seed']}.csv"
    res = run_episode(run=RUN, which="final", faults=faults,
                      adapter_cfg={"inhand_height_mode": job["opt"]},
                      start=(x, y, np.deg2rad(yaw)), seed=job["seed"], trace_path=trace,
                      use_recovery=True, extended_trace=True)
    kin = ArmKinematics(DEFAULT_MODEL)
    rows = list(csv.DictReader(trace.open(encoding="utf-8")))
    opened = None
    lifted = False
    low_est = []
    for r in rows:
        if int(r["grasped_est"]) != 1:
            continue
        q = np.array([float(r[f"q_{n}"]) for n in JOINT_NAMES])
        gz = float(kin.fk(q)["grasp_point"][2])
        lifted = lifted or gz > 0.025
        ex = float(r["est_x"])
        if gz < 0.015 and abs(ex - 0.39) < 0.035:
            low_est.append(ex)
        if opened is None and lifted and float(r["a_grip"]) <= 0.0:
            opened = {"t": float(r["t"]), "est_x": ex, "gp_z_mm": round(1e3 * gz, 1)}
    trace.unlink()   # 요약만 남긴다
    return {"num": num, "seed": job["seed"], "fault": job["fault"], "opt": job["opt"],
            "success": res["success"], "end_reason": res["end_reason"], "drops": res["drops"],
            "final_margin_mm": res["final_margin_mm"], "recovery_count": res["recovery_count"],
            "lifted": lifted, "held_no_open": bool(lifted and opened is None),
            "open_t": opened and opened["t"], "open_est_x": opened and round(opened["est_x"], 4),
            "open_gp_z_mm": opened and opened["gp_z_mm"],
            "low_est_x_max": round(max(low_est), 4) if low_est else None}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--hb", type=float, default=-0.010)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--zero-fixed-bias", action="store_true", help="회차별 고정 판독 편향(+8 mm)을 0 으로")
    ap.add_argument("--faults", nargs="+", default=["none", "hb"], choices=["none", "hb"])
    ap.add_argument("--out", default="reports/real_inrange/inhand_sim")
    args = ap.parse_args()
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    fl = [(f, hb) for f, hb in (("none", 0.0), (f"hb{int(round(args.hb * 1000))}", args.hb))
          if (f if f == "none" else "hb") in args.faults]
    jobs = [{"pose": p, "seed": s, "fault": f, "hb": hb, "opt": o, "out": str(out), "fixed_bias": not args.zero_fixed_bias}
            for f, hb in fl
            for o in ("none", "hold", "comp") for p in POSES for s in args.seeds]
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for r in ex.map(_job, jobs):
            rows.append(r)
            print(json.dumps(r, ensure_ascii=False), flush=True)
    (out / "results.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\n| fault | opt | success | held_no_open | drops>0 | open est x (med) | open gp z mm (med) | 판 근처 추정 x 최대 (med) |")
    for f in sorted({r["fault"] for r in rows}):
        for o in ("none", "hold", "comp"):
            g = [r for r in rows if r["fault"] == f and r["opt"] == o]
            ox = [r["open_est_x"] for r in g if r["open_est_x"] is not None]
            oz = [r["open_gp_z_mm"] for r in g if r["open_gp_z_mm"] is not None]
            lx = [r["low_est_x_max"] for r in g if r["low_est_x_max"] is not None]
            med = lambda v: round(float(np.median(v)), 4) if v else None  # noqa: E731
            print(f"| {f} | {o} | {sum(r['success'] for r in g)}/{len(g)} | {sum(r['held_no_open'] for r in g)} | "
                  f"{sum(1 for r in g if r['drops'] > 0)} | {med(ox)} | {med(oz)} | {med(lx)} |")


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
