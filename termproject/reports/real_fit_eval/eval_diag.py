"""W9 (docs/26 단계 B): 실물형 서보 프리셋에서 r1·p90 재평가 + 실패 단계 분리를 한 번에.

성공률은 tools.sim_faults.run_episode(eval_faults 와 같은 스위트·러너 프리셋·Jetson 지정)를 그대로 쓴다.
단계 분리용으로 RealisticSimRobot 을 기록용 서브클래스로 바꿔(이 스크립트 안에서만) step_q 직후의
StageTracker 단계·큐브 높이·양손가락 접촉을 trace 행과 나란히 남긴다. 물리·러너 경로는 바뀌지 않는다.

실패 단계 (max_stage 기준, W5 diag_deadband 와 같은 정의):
  approach = 한 번도 잡지 못함(접근 정체), lift = 잡았으나 들지 못함(들기 정체),
  carry = 들었으나 운반 중 낙하/시간 초과, place = 내려놓은 뒤 놓기·목표 실패.

  python reports/real_fit_eval/eval_diag.py --runs A_front_v1_r1:final --presets raw+chc+freeze \
      --suites real_fit real_fit_db --jetson pc tick --tag r1_pc_tick
"""
from __future__ import annotations

import argparse
import concurrent.futures
import csv
import sys
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import tools.sim_faults as _sf  # noqa: E402
from reports.jitter_fix.eval_faults import SUITES, jetson_spec, preset_cfg  # noqa: E402

PHASES = ("approach", "lift", "carry", "place")
_REC: list[dict] = []


class _RecRobot(_sf.RealisticSimRobot):
    """step_q 직후 단계·큐브 높이 기록 (계산 경로 무변경)."""

    def step_q(self, *a, **k):
        out = super().step_q(*a, **k)
        info = out[4]
        cp = self.cube_pos()
        _REC.append({"stage": int(info["stage"]), "cube_z_mm": float((cp[2] - self.rest_z) * 1000.0),
                     "contact": bool(info.get("both_fingers_contact", False))})
        return out


_sf.RealisticSimRobot = _RecRobot


def _f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def _phase(res) -> str | None:
    if res["success"]:
        return None
    ms = int(res["max_stage"])
    return PHASES[min(ms, 3)]


def _run_one(task):
    run_name, which, suite, faults, start, seed, preset, jspec = task
    faults = dict(faults)
    js = jetson_spec(jspec)
    if js is not None:
        faults["jetson"] = js
    _REC.clear()
    with tempfile.TemporaryDirectory() as td:
        tp = Path(td) / "trace.csv"
        res = _sf.run_episode(run=run_name, faults=faults, adapter_cfg=preset_cfg(preset), start=start, seed=seed,
                              trace_path=tp, which=which, use_recovery=True)
        rows = list(csv.DictReader(tp.open(encoding="utf-8")))
    rec = list(_REC)
    n = min(len(rows), len(rec))
    rows, rec = rows[:n], rec[:n]
    dt = 0.05
    st = np.array([r["stage"] for r in rec])
    q = {j: np.array([_f(r[f"q_{j}"]) for r in rows]) for j in ("shoulder_pan", "shoulder_lift", "elbow_flex")}
    tgt = {j: np.array([_f(r[f"tgt_{j}"]) for r in rows]) for j in ("shoulder_pan", "shoulder_lift", "elbow_flex")}
    trim = {"shoulder_pan": np.array([_f(r.get("trim_pan", 0.0)) for r in rows]),
            "shoulder_lift": np.array([_f(r["trim_lift"]) for r in rows]),
            "elbow_flex": np.array([_f(r["trim_elbow"]) for r in rows])}
    adz = np.array([_f(r["a_dz"]) for r in rows])
    # 추종 오차: 이번 스텝 명령(q_target + trim) − 다음 스텝 측정 [mrad]
    err = {}
    for j in q:
        cmd = tgt[j] + np.nan_to_num(trim[j])
        e = (cmd[:-1] - q[j][1:]) * 1000.0 if n > 1 else np.zeros(1)
        err[j] = e
    m_app = (st[:-1] == 0) if n > 1 else np.zeros(1, bool)
    m_g1 = (st[:-1] == 1) if n > 1 else np.zeros(1, bool)

    def _ma(x, m):
        x = x[m] if m.any() else np.array([])
        return round(float(np.mean(np.abs(x))), 2) if len(x) else None

    def _sm(x, m):   # 부호 있는 평균 (처짐 방향)
        x = x[m] if m.any() else np.array([])
        return round(float(np.mean(x)), 2) if len(x) else None

    t_stage = {}
    for s in range(1, 6):
        idx = np.where(st >= s)[0]
        t_stage[s] = round(float(idx[0]) * dt, 2) if len(idx) else None
    dwell1 = round(float((st == 1).sum()) * dt, 2)
    adz_g1 = round(float(np.mean(adz[st == 1])), 3) if (st == 1).any() else None
    cz_g1 = round(float(np.max([r["cube_z_mm"] for r, s in zip(rec, st) if s == 1])), 2) if (st == 1).any() else None
    lab = f"{run_name}:{which}" + ("" if preset == "none" else f"@{preset}") + ("" if jspec == "pc" else f"#{jspec}")
    return {"label": lab, "suite": suite, "seed": seed, "start": start,
            "success": bool(res["success"]), "end_reason": str(res["end_reason"]), "phase": _phase(res),
            "max_stage": int(res["max_stage"]), "drops": int(res["drops"]), "push_mm": float(res["cube_push_mm"]),
            "time_s": res["time_to_success_s"], "max_stall_s": res.get("max_stall_s"),
            "recovery_count": res.get("recovery_count", 0),
            "t_grasp": t_stage[1], "t_lift": t_stage[2], "t_place": t_stage[3], "t_release": t_stage[4],
            "dwell_grasped_s": dwell1, "adz_grasped_mean": adz_g1, "cube_z_max_grasped_mm": cz_g1,
            "err_lift_app_mrad": _ma(err["shoulder_lift"], m_app), "err_elbow_app_mrad": _ma(err["elbow_flex"], m_app),
            "err_pan_app_mrad": _ma(err["shoulder_pan"], m_app),
            "err_lift_g1_signed": _sm(err["shoulder_lift"], m_g1), "err_elbow_g1_signed": _sm(err["elbow_flex"], m_g1),
            "err_pan_g1_mrad": _ma(err["shoulder_pan"], m_g1),
            "trim_lift_max": round(float(np.nanmax(np.abs(trim["shoulder_lift"]))), 4) if n else 0.0,
            "trim_elbow_max": round(float(np.nanmax(np.abs(trim["elbow_flex"]))), 4) if n else 0.0,
            "trim_pan_max": round(float(np.nanmax(np.abs(np.nan_to_num(trim["shoulder_pan"])))), 4) if n else 0.0,
            **{k: v for k, v in res.items() if k.startswith("jet_") and np.isscalar(v)}}


def _mean(xs, nd=2):
    xs = [float(x) for x in xs if x is not None and np.isfinite(float(x))]
    return round(float(np.mean(xs)), nd) if xs else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--suites", nargs="+", required=True)
    ap.add_argument("--presets", nargs="+", default=["none"])
    ap.add_argument("--jetson", nargs="+", default=["pc"])
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seeds", type=int, nargs="*", default=None, help="스위트 시드 덮어쓰기(기본 스위트 정의)")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "out"))
    ap.add_argument("--tag", required=True)
    a = ap.parse_args()
    tasks = []
    for rw in a.runs:
        rn, wh = rw.split(":")
        for sn in a.suites:
            sd = SUITES[sn]
            for stt in sd["starts"]:
                for seed in (a.seeds if a.seeds is not None and stt is None else sd["seeds"]):
                    for pr in a.presets:
                        for js in a.jetson:
                            tasks.append((rn, wh, sn, dict(sd["faults"]), stt, seed, pr, js))
    with concurrent.futures.ProcessPoolExecutor(max_workers=a.workers) as ex:
        results = list(ex.map(_run_one, tasks))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with (out / f"episodes_{a.tag}.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(dict.fromkeys(k for r in results for k in r)))
        w.writeheader()
        w.writerows(results)
    summary: dict[str, Any] = {}
    for lab in dict.fromkeys(r["label"] for r in results):
        summary[lab] = {}
        for sn in a.suites:
            rs = [r for r in results if r["label"] == lab and r["suite"] == sn]
            if not rs:
                continue
            fails = [r for r in rs if not r["success"]]
            s = {"n": len(rs), "successes": sum(r["success"] for r in rs),
                 "phase": dict(Counter(r["phase"] for r in fails)),
                 "end_reasons": dict(Counter(r["end_reason"] for r in rs)),
                 "drops": sum(r["drops"] for r in rs),
                 "t_grasp_mean": _mean([r["t_grasp"] for r in rs]),
                 "dwell_grasped_mean": _mean([r["dwell_grasped_s"] for r in rs]),
                 "adz_grasped_mean": _mean([r["adz_grasped_mean"] for r in rs], 3),
                 "err_lift_app": _mean([r["err_lift_app_mrad"] for r in rs]),
                 "err_elbow_app": _mean([r["err_elbow_app_mrad"] for r in rs]),
                 "err_pan_app": _mean([r["err_pan_app_mrad"] for r in rs]),
                 "err_lift_g1_signed": _mean([r["err_lift_g1_signed"] for r in rs]),
                 "err_elbow_g1_signed": _mean([r["err_elbow_g1_signed"] for r in rs]),
                 "err_pan_g1": _mean([r["err_pan_g1_mrad"] for r in rs]),
                 "trim_lift_max_mean": _mean([r["trim_lift_max"] for r in rs], 4),
                 "trim_elbow_max_mean": _mean([r["trim_elbow_max"] for r in rs], 4),
                 "max_stall_mean": _mean([r["max_stall_s"] for r in rs]),
                 "failed": [(r["seed"], r["start"], r["end_reason"], r["phase"]) for r in fails]}
            summary[lab][sn] = s
            print(f"{lab:48s} {sn:16s} {s['successes']:2d}/{s['n']:2d} phase {s['phase']} "
                  f"tg {s['t_grasp_mean']} dw1 {s['dwell_grasped_mean']} adz1 {s['adz_grasped_mean']} "
                  f"eL {s['err_lift_app']} eE {s['err_elbow_app']} eP {s['err_pan_app']} "
                  f"g1L {s['err_lift_g1_signed']} g1E {s['err_elbow_g1_signed']} trimL {s['trim_lift_max_mean']} "
                  f"stall {s['max_stall_mean']} {s['end_reasons']}", flush=True)
    (out / f"summary_{a.tag}.yaml").write_text(yaml.safe_dump(summary, allow_unicode=True, sort_keys=False),
                                              encoding="utf-8")


if __name__ == "__main__":
    main()
