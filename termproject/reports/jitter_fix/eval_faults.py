"""W1 sim_faults 벤치마크 (docs/23 §2.3 표와 같은 스위트 정의·real.yaml 러너 설정·RecoveryWrapper).

스위트: ideal(seed 0..9), ideal_boundary(27격자), occ_real, joint_db_day2.
러너 팔 변화량 제한 방식은 real.yaml `arm_rate_limit_mode: auto` → 각 run 의 control.joint_rate_limit 을 따른다.

  python reports/jitter_fix/eval_faults.py --runs A_sym_horiz_p90:final A_sym_horiz_p90_uni:best --workers 3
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
from tools.sim_faults import run_episode  # noqa: E402

_FORCE_MODE = None


def _patch_rate_limit(mode):
    """--force-rate-limit: run_config 의 control.joint_rate_limit 을 덮어써 재학습 없이 시험 (시뮬 램프 + 러너 auto)."""
    global _FORCE_MODE
    _FORCE_MODE = mode
    orig = _sf.load_run_bundle

    def patched(run, which="best"):
        cfg, model = orig(run, which)
        cfg.setdefault("control", {})["joint_rate_limit"] = mode
        return cfg, model
    _sf.load_run_bundle = patched

_REAL = {"close_time_s": 1.2, "occlusion": "recommended", "noise_xy_m": 0.0003, "smoothing_alpha": 0.6,
         "max_jump_m": 0.03, "workspace_xy": {"x": [0.18, 0.45], "y": [-0.13, 0.13]}}
SUITES = {
    "ideal": {"faults": {"plan_a": True}, "starts": [None], "seeds": list(range(10))},
    "ideal_boundary": {"faults": {"plan_a": True},
                       "starts": [(x, y, yaw) for x in (0.27, 0.30, 0.33) for y in (-0.06, 0.0, 0.06)
                                  for yaw in (0.0, 0.3927, 0.7854)],
                       "seeds": [0]},
    "occ_real": {"faults": {"name": "occ_real", "plan_a": True, **_REAL}, "starts": [None], "seeds": list(range(10))},
    "joint_db_day2": {"faults": {"name": "joint_db_day2", "plan_a": True,
                                 "deadband_rad": [0.015, 0.030, 0.040, 0.015, 0.015, 0.0], **_REAL},
                      "starts": [None], "seeds": list(range(10))},
}
_DB_DAY2 = [0.015, 0.030, 0.040, 0.015, 0.015, 0.0]
for _k in (0.5, 1.5):   # W6 불감대 크기 스윕 (day2 × k)
    SUITES[f"joint_db_day2_x{_k}"] = {"faults": {"name": f"joint_db_day2_x{_k}", "plan_a": True,
                                                 "deadband_rad": [v * _k for v in _DB_DAY2], **_REAL},
                                      "starts": [None], "seeds": list(range(10))}


# W7 실물 동정 서보 프리셋 (tools/servo_models.py, real/config/servo_fit.yaml). 카메라 결함은 _REAL 과 같게 둔다.
#   real_fit*        : 띠 + 지연 + 1차 응답 (dynamics=True)
#   real_fit*_db     : 띠(불감대)만 (dynamics=False) — 불감대 효과 분리
for _p in ("real_fit", "real_fit_pan0", "real_fit_pan_hi"):
    SUITES[_p] = {"faults": {"name": _p, "plan_a": True, "servo_preset": _p, **_REAL},
                  "starts": [None], "seeds": list(range(10))}
    SUITES[f"{_p}_db"] = {"faults": {"name": f"{_p}_db", "plan_a": True, "servo_preset": _p,
                                     "servo_dynamics": False, **_REAL},
                          "starts": [None], "seeds": list(range(10))}


def jetson_spec(spec: str):
    """W6 Jetson 모델 지정. 'pc' = 기존 PC 주기 서보 경로(jetson 없음, W5 와 같음) | 'tick' = Jetson 50 Hz 틱, 보상 off
    | '<mode>[,eps=..][,rel=..][,dbs=..][,mv=..][,ns=..][,mx=..][,hz=..]' = 보상 mode(inverse|dither|directional|stall),
      보상 db = joints.yaml db_rad × dbs, hz = Jetson control_hz (기본 joints.yaml 50),
      sync = 틱 동기 off|time_interp (W8, 기본 joints.yaml tick_sync). 예: tick,sync=time_interp
      vs = 램프 최고 속도 배율 (W13, 팔 관절만; 실물 단일 소유자 joints.yaml max_vel_rad_s). 예: tick,hz=100,vs=0.5"""
    if spec == "pc":
        return None
    parts = spec.split(",")
    c: dict[str, Any] = {"mode": "off" if parts[0] == "tick" else parts[0]}
    out: dict[str, Any] = {"deadband_comp": c}
    for kv in parts[1:]:
        k, v = kv.split("=", 1)
        if k == "hz":                     # Jetson control_hz 덮어쓰기 (20 = PC 주기와 같음 → 기존 경로와 같은 물리)
            out["control_hz"] = float(v)
            continue
        if k == "sync":                   # W8 틱 동기 덮어쓰기: off | time_interp (기본 joints.yaml tick_sync)
            out["tick_sync"] = v
            continue
        if k == "servo":                  # W8 서보 모델 틱당 한계: ramp(기본, W6) | write_speed(joints.yaml 실물 서보 속도)
            out["servo_speed"] = v
            continue
        if k == "vs":                     # W13 T3: Jetson 틱 램프 최고 속도 배율 (팔 관절만, 서보 한계 불변)
            out["vel_scale"] = float(v)
            continue
        if k == "lead":                   # W8 time_interp 표본 앞섬 [틱] (기본 joints.yaml tick_sync_lead_ticks)
            out["tick_sync_lead_ticks"] = float(v)
            continue
        key = {"eps": "eps_rad", "rel": "release_rad", "dbs": "db_scale", "mv": "move_eps_rad",
               "ns": "stall_samples", "mx": "max_blocked_samples",
               "lu": "learn_up", "ld": "learn_down", "rev": "rev_eps_rad",
               "init": "db_init_frac", "bf": "band_frac", "band": "band_source",
               "ff": "lead_source", "ffs": "lead_scale"}[k]
        if key in ("band_source", "lead_source"):          # W12: band 역보상 띠 출처 (servo_fit = real/config/servo_fit.yaml 측정 관절)
            c[key] = v
            continue
        c[key] = int(v) if key in ("stall_samples", "max_blocked_samples") else float(v)
    return out
# 러너 보정 묶음 프리셋 (real.yaml runner 위에 덮어씀). none = real.yaml 그대로.
_OFF = {k: v for k, v in _sf.ADAPTER_ALL_OFF.items() if k != "grasp_roll_offset_rad"}   # 단일 정의 (sim_faults)
_ON = {"trim_ki": 4.5, "freeze_vision_dist_m": 0.045, "close_hold_q_rad": 0.16, "gripper_open_boost_rad": 0.06,
       "approach_guard_z_m": 0.055, "target_smooth_alpha": 0.70, "max_arm_target_delta_rad": 0.04,
       "grasp_obs_remap_enabled": True, "grasp_obs_recenter_enabled": True, "grasp_roll_window_rad": 0.785,
       "recovery_enabled": True, "open_hold_q_rad": 0.40, "release_latch_enabled": True,
       "estimator_resight_guard": True, "floor_anti_windup_goal_z_m": 0.007,
       "close_hold_c": "contract"}   # W5: 닫힘 대기 값을 정책 run_config control.close_hold 계약에서 읽음
GROUPS = {  # 키 묶음 (함께 켜야 의미가 있는 것끼리)
    "trim": ["trim_ki", "floor_anti_windup_goal_z_m"], "freeze": ["freeze_vision_dist_m"], "close_hold": ["close_hold_q_rad"],
    "chc": ["close_hold_c"],
    "open_boost": ["gripper_open_boost_rad"], "guard": ["approach_guard_z_m"],
    "smooth": ["target_smooth_alpha", "max_arm_target_delta_rad"],
    "remap": ["grasp_obs_remap_enabled"], "recenter": ["grasp_obs_recenter_enabled"], "roll_win": ["grasp_roll_window_rad"],
    "recovery": ["recovery_enabled"], "release": ["open_hold_q_rad", "release_latch_enabled", "estimator_resight_guard"],
}


def preset_cfg(spec: str):
    """'none' = real.yaml 그대로, 'raw' = 보정 전부 off, 'raw+a+b' = off 에서 그룹 a,b 만 켬, 'full-a-b' = real.yaml 에서 a,b 끔."""
    if spec in ("none", "full"):
        return None
    if spec.startswith("raw"):
        cfg = dict(_OFF)
        for g in [x for x in spec.split("+")[1:] if x]:
            if "=" in g:                       # key=value 직접 지정 (예: trim_ki=8)
                k, v = g.split("=", 1)
                cfg[k] = yaml.safe_load(v)
                continue
            for k in GROUPS[g]:
                if k == "close_hold_c":
                    cfg["close_hold_q_rad"] = _ON[k]
                else:
                    cfg[k] = _ON[k]
        return cfg
    if spec.startswith("full"):
        cfg = {}
        for g in [x for x in spec.split("-")[1:] if x]:
            for k in GROUPS[g]:
                cfg[k] = _OFF[k]
        return cfg
    raise ValueError(spec)


# W13 T4a 단계 도달 (pickplace.geometry.STAGE_NAMES 순서: 0 approach 1 grasped 2 lifted 3 placed 4 released 5 success)
from pickplace.geometry import STAGE_NAMES  # noqa: E402
STAGE_REACH = {name: i for i, name in enumerate(STAGE_NAMES) if i > 0}


def stage_reach(rs):
    """단계별 도달 횟수 (max_stage ≥ i) + 끝 시점 밑면 4꼭짓점이 목표 안(in_goal_end, 놓기 정밀도)."""
    out = {name: sum(int(r["max_stage"]) >= i for r in rs) for name, i in STAGE_REACH.items()}
    out["in_goal_end"] = sum(1 for r in rs if r.get("final_margin_mm") is not None and float(r["final_margin_mm"]) >= 0.0)
    return out


ARM = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex")


def _nm(xs, nd):
    xs = [float(x) for x in xs if x is not None]
    xs = [x for x in xs if np.isfinite(x)]
    return round(float(np.mean(xs)), nd) if xs else None


_KIN = None


def _gp_z(q_rows):
    global _KIN
    from pickplace.env import DEFAULT_MODEL
    from pickplace.kinematics import ArmKinematics
    if _KIN is None:
        _KIN = ArmKinematics(DEFAULT_MODEL)
    return np.array([float(_KIN.fk(q)["grasp_point"][2]) for q in q_rows])


def _run_one(task):
    run_name, which, suite, faults, start, seed, preset, jspec = task
    faults = dict(faults)
    js = jetson_spec(jspec)
    if js is not None:
        faults["jetson"] = js
    with tempfile.TemporaryDirectory() as td:
        tp = Path(td) / "trace.csv"
        res = run_episode(run=run_name, faults=faults, adapter_cfg=preset_cfg(preset), start=start, seed=seed,
                          trace_path=tp, which=which, use_recovery=True)
        rows = list(csv.DictReader(tp.open(encoding="utf-8")))
    g = np.array([r["grasped_est"] in ("1", "True", "true") for r in rows])
    adz = np.array([float(r["a_dz"]) for r in rows])
    tgt = np.array([[float(r[f"tgt_{j}"]) for j in ARM] for r in rows])
    carry_s = float(g.sum()) * 0.05
    adz_rev = float("nan")
    if g.sum() >= 6:
        a = adz[g]
        adz_rev = float((np.diff(np.sign(np.diff(a))) != 0).sum()) / carry_s
    dtgt = np.max(np.abs(np.diff(tgt, axis=0)), axis=1) if len(tgt) > 1 else np.zeros(1)
    # W6 떨림 지표 (reports/jitter_fix/jitter_metrics.py 정의, 운반 = grasped_est 구간): a10 [mm], adz_rev_db [/s]
    from reports.jitter_fix.jitter_metrics import a10 as _a10
    a10_mm = adz_rev_db = float("nan")
    if g.sum() >= 8:
        qcols = [c for c in rows[0] if c.startswith("q_")]
        qg = np.array([[float(r[c]) for c in qcols] for r, gg in zip(rows, g) if gg])
        a10_mm = _a10(_gp_z(qg)) * 1000.0
        da = np.diff(adz[g])
        da = da[np.abs(da) > 0.02]
        adz_rev_db = float((np.sign(da[1:]) != np.sign(da[:-1])).sum()) / carry_s if len(da) > 1 else 0.0
    lab = f"{run_name}:{which}" + ("" if preset == "none" else f"@{preset}") + ("" if jspec == "pc" else f"#{jspec}")
    return {"label": lab, "suite": suite, "seed": seed, "start": start,
            "success": bool(res["success"]), "end_reason": str(res["end_reason"]),
            "first_grasp": bool(res.get("first_grasp_success", False)), "drops": int(res["drops"]),
            "push_mm": float(res["cube_push_mm"]), "time_s": res["time_to_success_s"],
            "carry_est_s": round(carry_s, 2), "adz_rev_carry": round(adz_rev, 2),
            "max_dtgt_arm": round(float(np.max(dtgt)), 4),
            "a10_mm": round(a10_mm, 3), "adz_rev_db": round(adz_rev_db, 2),
            "max_stall_s": res.get("max_stall_s"),
            "max_stage": int(res["max_stage"]), "final_margin_mm": res.get("final_margin_mm"),
            **{k: v for k, v in res.items() if k.startswith("jet_")}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help="run:which ...")
    ap.add_argument("--suites", nargs="*", default=list(SUITES))
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "sim_faults"))
    ap.add_argument("--presets", nargs="*", default=["none"], help="none | raw | raw+g1+g2 | full-g1 (GROUPS)")
    ap.add_argument("--force-rate-limit", choices=["per_joint", "uniform"], default=None)
    ap.add_argument("--jetson", nargs="*", default=["pc"], help="W6: pc | tick | <mode>[,eps=..][,rel=..][,dbs=..]")
    ap.add_argument("--tag", default=None, help="출력 파일 이름 꼬리표 (기본: runs+presets)")
    a = ap.parse_args()
    if a.force_rate_limit:
        _patch_rate_limit(a.force_rate_limit)
    def _split(rw):   # 'run:which' 또는 'run:which@p1,p2' (W13: 정책별 preset 덮어쓰기)
        if "@" in rw:
            base, ps = rw.split("@", 1)
            return base, ps.split(",")
        return rw, list(a.presets)
    tasks = []
    for rw0 in a.runs:
        rw, presets = _split(rw0)
        run_name, which = rw.split(":")
        for sn in a.suites:
            sd = SUITES[sn]
            for st in sd["starts"]:
                for seed in sd["seeds"]:
                    for pr in presets:
                        for js in a.jetson:
                            tasks.append((run_name, which, sn, dict(sd["faults"]), st, seed, pr, js))
    with concurrent.futures.ProcessPoolExecutor(max_workers=a.workers) as ex:
        results = list(ex.map(_run_one, tasks))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = "__".join(r.replace(":", "_").replace("@", "_").replace(",", "_").replace("+", "p") for r in a.runs) + (f"__force_{a.force_rate_limit}" if a.force_rate_limit else "")
    if a.presets != ["none"]:
        tag += "__" + "_".join(p.replace("+", "p").replace("-", "m") for p in a.presets)[:120]
    if a.tag:
        tag = a.tag
    with (out / f"episodes_{tag}.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in results for k in r)))
        w.writeheader()
        w.writerows(results)
    summary: dict[str, Any] = {}
    labels = [rw + ("" if pr == "none" else f"@{pr}") + ("" if js == "pc" else f"#{js}")
              for rw, prs in map(_split, a.runs) for pr in prs for js in a.jetson]
    for lab in labels:
        summary[lab] = {}
        for sn in a.suites:
            rs = [r for r in results if r["label"] == lab and r["suite"] == sn]
            ts = [r["time_s"] for r in rs if r["time_s"] is not None]
            summary[lab][sn] = {
                "n": len(rs), "successes": sum(r["success"] for r in rs),
                "first_grasp": sum(r["first_grasp"] for r in rs),
                "drops": sum(r["drops"] for r in rs),
                "push_mm_mean": round(float(np.mean([r["push_mm"] for r in rs])), 2),
                "time_success_mean_s": round(float(np.mean(ts)), 2) if ts else None,
                "carry_est_mean_s": round(float(np.mean([r["carry_est_s"] for r in rs])), 2),
                "adz_rev_carry_mean": round(float(np.nanmean([r["adz_rev_carry"] for r in rs])), 2),
                "a10_mm_mean": _nm([r["a10_mm"] for r in rs], 3),
                "adz_rev_db_mean": _nm([r["adz_rev_db"] for r in rs], 2),
                **{k + "_mean": _nm([r.get(k, float("nan")) for r in rs], 4)
                   for k in ("jet_write_tv_rad_s", "jet_write_rev_s", "jet_comp_frac", "jet_track_err_mrad")
                   if k in rs[0]},
                **({"jet_overshoot_rad_max": round(float(max(r["jet_overshoot_rad"] for r in rs)), 4)}
                   if "jet_overshoot_rad" in rs[0] else {}),
                **({"jet_db_hat_max_mean": [round(float(v), 4) for v in
                                            np.mean([r["jet_db_hat_max"] for r in rs], axis=0)]}
                   if "jet_db_hat_max" in rs[0] else {}),
                "stage_reach": stage_reach(rs),
                "end_reasons": dict(Counter(r["end_reason"] for r in rs)),
                "failed_seeds": [(r["seed"], r["start"], r["end_reason"]) for r in rs if not r["success"]],
            }
            s = summary[lab][sn]
            print(f"{lab:40s} {sn:15s} {s['successes']:2d}/{s['n']:2d}  drops {s['drops']}  "
                  f"t {s['time_success_mean_s']}  carry {s['carry_est_mean_s']}  adz_rev {s['adz_rev_carry_mean']}  "
                  f"a10 {s['a10_mm_mean']}  adz_rev_db {s['adz_rev_db_mean']}  "
                  f"tv {s.get('jet_write_tv_rad_s_mean')}  rev {s.get('jet_write_rev_s_mean')}  "
                  f"ov {s.get('jet_overshoot_rad_max')}  te {s.get('jet_track_err_mrad_mean')}  "
                  f"dbh {s.get('jet_db_hat_max_mean')}  stages {list(s['stage_reach'].values())}  {s['end_reasons']}",
                  flush=True)
    (out / f"summary_{tag}.yaml").write_text(yaml.safe_dump(summary, allow_unicode=True, sort_keys=False),
                                              encoding="utf-8")


if __name__ == "__main__":
    main()
