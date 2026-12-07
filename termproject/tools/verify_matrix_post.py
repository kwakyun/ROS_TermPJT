"""수정 후(P0/P1 + RecoveryWrapper) 블랙박스 결함 매트릭스 재검증 러너 (I9).

A8(Before) 대비 After(`planA_fixed`, `planA_fixed_recovery`) 성능 및
`A_sym_v8` vs `B_dr_v8` 최종 비교를 수행한다.

실행:
  python -m tools.verify_matrix_post --quick --workers 8
  python -m tools.verify_matrix_post --resume --workers 8
  python -m tools.verify_matrix_post --report-only
"""
from __future__ import annotations

import os

# 멀티프로세싱 시 각 워커의 BLAS/Torch 스레드 폭주 방지
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
import concurrent.futures
import json
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from pickplace.env import ROOT
from tools.sim_fault_matrix import (
    FAULT_SPECS,
    FULL_SEEDS,
    FULL_X,
    FULL_Y,
    FULL_YAW_DEG,
    QUICK_SEEDS,
    QUICK_STARTS,
    _worker_init,
    bucket_counts,
    load_jsonl,
)
from tools.sim_faults import run_episode

OUT_DIR = ROOT / "reports" / "fault_matrix_post"
BEFORE_A8_JSONL = ROOT / "reports" / "fault_matrix" / "results.jsonl"

A_FAULTS = [
    "ideal",
    "occ_real",
    "bias_10mm",
    "deadband_0.02",
    "deadband_0.04",
    "day1",
    "day1_no_occ",
    "day1_no_servo",
]
MAIN_CONFIGS = ["off", "planA_fixed", "planA_fixed_recovery"]

# Plan A P0 수정 후 freeze / hold / trim 기여도 재측정용 절제(ablation)
ABLATION_FAULTS = ["day1", "day1_no_occ", "day1_no_servo"]
ABLATION_CONFIGS_BY_FAULT: dict[str, list[str]] = {
    "day1": ["planA_fixed_no_trim", "planA_fixed_no_freeze", "planA_fixed_no_hold"],
    "day1_no_occ": ["planA_fixed_no_freeze", "planA_fixed_no_hold"],
    "day1_no_servo": ["planA_fixed_no_freeze", "planA_fixed_no_hold"],
}

B_FAULTS = ["ideal", "occ_real", "bias_10mm", "day1"]
B_CONFIGS = ["off", "planA_fixed", "planA_fixed_recovery"]

# real/config/real.yaml["runner"] 기준 오버라이드 + use_recovery 플래그
CONFIG_SPECS: dict[str, dict[str, Any]] = {
    "off": {
        "adapter_cfg": {
            "trim_ki": 0.0,
            "freeze_vision_dist_m": 0.0,
            "close_hold_q_rad": None,
            "recovery_enabled": False,
        },
        "use_recovery": False,
    },
    "planA_fixed": {
        "adapter_cfg": {
            "recovery_enabled": False,
        },
        "use_recovery": False,
    },
    "planA_fixed_recovery": {
        "adapter_cfg": {
            "recovery_enabled": True,
        },
        "use_recovery": True,
    },
    "planA_fixed_no_trim": {
        "adapter_cfg": {
            "trim_ki": 0.0,
            "recovery_enabled": False,
        },
        "use_recovery": False,
    },
    "planA_fixed_no_freeze": {
        "adapter_cfg": {
            "freeze_vision_dist_m": 0.0,
            "recovery_enabled": False,
        },
        "use_recovery": False,
    },
    "planA_fixed_no_hold": {
        "adapter_cfg": {
            "close_hold_q_rad": None,
            "recovery_enabled": False,
        },
        "use_recovery": False,
    },
}


def _task_key(row: dict[str, Any]) -> tuple[str, str, str, float, float, int, int]:
    return (
        str(row["policy"]),
        str(row["fault_name"]),
        str(row["config_name"]),
        round(float(row["x"]), 4),
        round(float(row["y"]), 4),
        int(row["yaw_deg"]),
        int(row["seed"]),
    )


def _run_task(task: dict[str, Any]) -> dict[str, Any]:
    policy = task["policy"]
    fault_name = task["fault_name"]
    config_name = task["config_name"]
    f_spec = FAULT_SPECS[fault_name]
    c_spec = CONFIG_SPECS[config_name]
    res = run_episode(
        run=policy,
        faults=f_spec["faults"],
        adapter_cfg=c_spec["adapter_cfg"],
        start=(task["x"], task["y"], math.radians(task["yaw_deg"])),
        seed=task["seed"],
        which="best",
        use_recovery=bool(c_spec["use_recovery"]),
    )
    return {
        "policy": policy,
        "fault_group": f_spec["group"],
        "fault_name": fault_name,
        "config_name": config_name,
        "cell_id": f"{policy}__{fault_name}__{config_name}",
        "x": round(float(task["x"]), 4),
        "y": round(float(task["y"]), 4),
        "yaw_deg": int(task["yaw_deg"]),
        **res,
    }


def build_cell_list() -> list[tuple[str, str, str]]:
    cells: list[tuple[str, str, str]] = []
    for fn in A_FAULTS:
        for cn in MAIN_CONFIGS:
            cells.append(("A_sym_v8", fn, cn))
    for fn in ABLATION_FAULTS:
        for cn in ABLATION_CONFIGS_BY_FAULT[fn]:
            cells.append(("A_sym_v8", fn, cn))
    for fn in B_FAULTS:
        for cn in B_CONFIGS:
            cells.append(("B_dr_v8", fn, cn))
    return cells


def build_tasks(
    quick: bool,
    reduced_yaw: bool,
    seeds: list[int] | None = None,
) -> list[dict[str, Any]]:
    if quick:
        starts = QUICK_STARTS
        use_seeds = QUICK_SEEDS
    else:
        yaws = [0, 45] if reduced_yaw else FULL_YAW_DEG
        starts = [(x, y, yaw) for x in FULL_X for y in FULL_Y for yaw in yaws]
        use_seeds = list(seeds) if seeds is not None else list(FULL_SEEDS)

    tasks: list[dict[str, Any]] = []
    for pol, fn, cn in build_cell_list():
        for sx, sy, syaw in starts:
            for sd in use_seeds:
                tasks.append({
                    "policy": pol,
                    "fault_name": fn,
                    "config_name": cn,
                    "x": sx,
                    "y": sy,
                    "yaw_deg": syaw,
                    "seed": sd,
                })
    return tasks


def summarize_post_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"n": 0}
    succ = sum(1 for r in rows if r["success"])
    fg = sum(1 for r in rows if r["first_grasp_success"])
    drop_end = sum(1 for r in rows if str(r["end_reason"]) == "dropped")
    drop_any = sum(1 for r in rows if int(r.get("drops", 0)) > 0)
    rec_ep = sum(1 for r in rows if int(r.get("recovery_count", 0)) > 0)
    reasons: dict[str, int] = {}
    trig_counts: dict[str, int] = {}
    for r in rows:
        er = str(r["end_reason"])
        reasons[er] = reasons.get(er, 0) + 1
        for tr in r.get("recovery_triggers", []) or []:
            tname = str(tr)
            trig_counts[tname] = trig_counts.get(tname, 0) + 1
    fc_times = [r["first_close_t"] for r in rows if r["first_close_t"] is not None]
    succ_times = [r["time_to_success_s"] for r in rows if r["time_to_success_s"] is not None]
    return {
        "n": n,
        "success_count": succ,
        "success_rate": succ / n,
        "first_grasp_count": fg,
        "first_grasp_rate": fg / n,
        "drop_end_count": drop_end,
        "drop_end_rate": drop_end / n,
        "drop_any_rate": drop_any / n,
        "mean_retry": float(np.mean([r["retry_count"] for r in rows])),
        "mean_recovery_count": float(np.mean([r.get("recovery_count", 0) for r in rows])),
        "recovery_episode_rate": rec_ep / n,
        "recovery_triggers": trig_counts,
        "mean_max_stall_s": float(np.mean([r["max_stall_s"] for r in rows])),
        "mean_stall_time_s": float(np.mean([r["stall_time_s"] for r in rows])),
        "mean_push_mm": float(np.mean([r["cube_push_mm"] for r in rows])),
        "mean_visible": float(np.mean([r["visible_fraction"] for r in rows])),
        "mean_first_close_t": float(np.mean(fc_times)) if fc_times else None,
        "mean_time_to_success_s": float(np.mean(succ_times)) if succ_times else None,
        "end_reasons": reasons,
    }


def _load_a8_before() -> tuple[dict[tuple[str, str], list[dict[str, Any]]], dict[tuple[str, str], dict[str, Any]]]:
    by_cell: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    if BEFORE_A8_JSONL.exists():
        for r in load_jsonl(BEFORE_A8_JSONL):
            by_cell[(str(r["fault_name"]), str(r["config_name"]))].append(r)
    stats = {k: summarize_post_rows(v) for k, v in by_cell.items()}
    return by_cell, stats


def write_table_md(rows: list[dict[str, Any]], out_md: Path, meta: dict[str, Any]) -> dict[str, Any]:
    by_cell: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_cell[(str(r["policy"]), str(r["fault_name"]), str(r["config_name"]))].append(r)
    stats = {k: summarize_post_rows(v) for k, v in by_cell.items()}

    a8_by_cell, a8_stats = _load_a8_before()

    xs = sorted({round(float(r["x"]), 4) for r in rows})
    ys = sorted({round(float(r["y"]), 4) for r in rows})
    yaws = sorted({int(r["yaw_deg"]) for r in rows})
    seeds = sorted({int(r["seed"]) for r in rows})

    def _pct(s: dict[str, Any] | None, key: str = "success_rate") -> str:
        if not s or s.get("n", 0) == 0:
            return "-"
        return f"{s[key] * 100.0:.1f}%"

    def _pct_cnt(s: dict[str, Any] | None, cnt_key: str, rate_key: str) -> str:
        if not s or s.get("n", 0) == 0:
            return "-"
        return f"{s[rate_key] * 100.0:.1f}% ({s[cnt_key]}/{s['n']})"

    def _delta_pp(s_new: dict[str, Any] | None, s_old: dict[str, Any] | None, key: str = "success_rate") -> str:
        if not s_new or not s_old or s_new.get("n", 0) == 0 or s_old.get("n", 0) == 0:
            return "-"
        return f"{(s_new[key] - s_old[key]) * 100.0:+.1f}"

    lines: list[str] = [
        "# Post-Fix Fault Matrix Verification (I9)",
        "",
        f"- Total episodes: `{len(rows)}` | Quick: `{meta.get('quick', False)}` | Elapsed: `{meta.get('elapsed_s', 0.0):.1f} s`",
        f"- Grid: x={xs}, y={ys}, yaw_deg={yaws}, seeds={seeds}",
        "- Configs: `off` (Plan A/Recovery OFF), `planA_fixed` (P0-fixed `RealRunnerAdapter` + `real.yaml`, Recovery OFF), `planA_fixed_recovery` (+ `RecoveryWrapper` ON)",
        f"- Before baseline source: `{BEFORE_A8_JSONL.relative_to(ROOT)}` (A8, `A_sym_v8`, N=81/cell)",
        "",
        "## 1. A_sym_v8 Before (A8) vs After (Post-Fix) Comparison",
        "",
        "| Fault | A8 off | A8 on | Post off | Post planA_fixed | Post planA_fixed_recovery | Δ fixed vs A8 on (%p) | Δ rec vs A8 on (%p) | A8 on Drop | Post fixed Drop | Post rec Drop | Post rec Triggers |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]

    before_after_summary: dict[str, Any] = {}
    for fn in A_FAULTS:
        b_off = a8_stats.get((fn, "off"))
        b_on = a8_stats.get((fn, "on"))
        p_off = stats.get(("A_sym_v8", fn, "off"))
        p_fix = stats.get(("A_sym_v8", fn, "planA_fixed"))
        p_rec = stats.get(("A_sym_v8", fn, "planA_fixed_recovery"))
        trigs = p_rec["recovery_triggers"] if p_rec and p_rec.get("n", 0) > 0 else {}
        lines.append(
            f"| {fn} "
            f"| {_pct_cnt(b_off, 'success_count', 'success_rate')} "
            f"| {_pct_cnt(b_on, 'success_count', 'success_rate')} "
            f"| {_pct_cnt(p_off, 'success_count', 'success_rate')} "
            f"| {_pct_cnt(p_fix, 'success_count', 'success_rate')} "
            f"| {_pct_cnt(p_rec, 'success_count', 'success_rate')} "
            f"| {_delta_pp(p_fix, b_on)} "
            f"| {_delta_pp(p_rec, b_on)} "
            f"| {_pct(b_on, 'drop_end_rate')} "
            f"| {_pct(p_fix, 'drop_end_rate')} "
            f"| {_pct(p_rec, 'drop_end_rate')} "
            f"| `{trigs}` |"
        )
        before_after_summary[fn] = {
            "a8_off": round(b_off["success_rate"], 4) if b_off and b_off["n"] else None,
            "a8_on": round(b_on["success_rate"], 4) if b_on and b_on["n"] else None,
            "post_off": round(p_off["success_rate"], 4) if p_off and p_off["n"] else None,
            "post_planA_fixed": round(p_fix["success_rate"], 4) if p_fix and p_fix["n"] else None,
            "post_planA_fixed_recovery": round(p_rec["success_rate"], 4) if p_rec and p_rec["n"] else None,
            "a8_on_drop": round(b_on["drop_end_rate"], 4) if b_on and b_on["n"] else None,
            "post_planA_fixed_drop": round(p_fix["drop_end_rate"], 4) if p_fix and p_fix["n"] else None,
            "post_planA_fixed_recovery_drop": round(p_rec["drop_end_rate"], 4) if p_rec and p_rec["n"] else None,
        }

    # 2. A_sym_v8 Full Cell Metrics
    lines.extend([
        "",
        "## 2. A_sym_v8 Full Cell Metrics",
        "",
        "| Fault | Config | N | Success | 1st Grasp | Drop (end) | Drop (any) | Retry | Rec Count | Max Stall (s) | Push (mm) | Visible | Time-to-Succ (s) | End Reasons |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ])
    for fn in A_FAULTS:
        cns = list(MAIN_CONFIGS) + ABLATION_CONFIGS_BY_FAULT.get(fn, [])
        for cn in cns:
            s = stats.get(("A_sym_v8", fn, cn))
            if not s or s["n"] == 0:
                continue
            tts = f"{s['mean_time_to_success_s']:.2f}" if s["mean_time_to_success_s"] is not None else "-"
            lines.append(
                f"| {fn} | {cn} | {s['n']} "
                f"| {s['success_rate']*100:.1f}% ({s['success_count']}/{s['n']}) "
                f"| {s['first_grasp_rate']*100:.1f}% "
                f"| {s['drop_end_rate']*100:.1f}% "
                f"| {s['drop_any_rate']*100:.1f}% "
                f"| {s['mean_retry']:.2f} "
                f"| {s['mean_recovery_count']:.2f} "
                f"| {s['mean_max_stall_s']:.2f} "
                f"| {s['mean_push_mm']:.2f} "
                f"| {s['mean_visible']*100:.1f}% "
                f"| {tts} "
                f"| `{s['end_reasons']}` |"
            )

    # 3. ideal side-effect & freeze / hold / trim contribution Before vs After
    lines.extend([
        "",
        "## 3. Plan A Feature Contribution (planA_fixed - planA_fixed_no_X, %p) & `ideal` Side-Effect Check",
        "",
        f"- `ideal` A_sym_v8: A8 `off` **{_pct(a8_stats.get(('ideal', 'off')))}** | "
        f"A8 `on` **{_pct(a8_stats.get(('ideal', 'on')))}** | "
        f"Post `off` **{_pct(stats.get(('A_sym_v8', 'ideal', 'off')))}** | "
        f"Post `planA_fixed` **{_pct(stats.get(('A_sym_v8', 'ideal', 'planA_fixed')))}** | "
        f"Post `planA_fixed_recovery` **{_pct(stats.get(('A_sym_v8', 'ideal', 'planA_fixed_recovery')))}**",
        "",
        "| Combo Fault | A8 on | Post planA_fixed | A8 freeze (%p) | Post freeze (%p) | A8 hold (%p) | Post hold (%p) | A8 trim (%p) | Post trim (%p) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    contrib_summary: dict[str, dict[str, float | None]] = {}
    for fn in ABLATION_FAULTS:
        a_on = a8_stats.get((fn, "on"))
        p_fix = stats.get(("A_sym_v8", fn, "planA_fixed"))

        def _ab_pp(src: dict[tuple[Any, ...], dict[str, Any]], key_base: tuple[Any, ...], cfg_no: str) -> float | None:
            s_full = src.get(key_base)
            s_sub = src.get((*key_base[:-1], cfg_no))
            if not s_full or not s_sub or s_full.get("n", 0) == 0 or s_sub.get("n", 0) == 0:
                return None
            return round((s_full["success_rate"] - s_sub["success_rate"]) * 100.0, 1)

        a8_frz = _ab_pp(a8_stats, (fn, "on"), "on_no_freeze")
        p_frz = _ab_pp(stats, ("A_sym_v8", fn, "planA_fixed"), "planA_fixed_no_freeze")
        a8_hld = _ab_pp(a8_stats, (fn, "on"), "on_no_hold")
        p_hld = _ab_pp(stats, ("A_sym_v8", fn, "planA_fixed"), "planA_fixed_no_hold")
        a8_trm = _ab_pp(a8_stats, (fn, "on"), "on_no_trim")
        p_trm = _ab_pp(stats, ("A_sym_v8", fn, "planA_fixed"), "planA_fixed_no_trim")

        def _fmt_pp(v: float | None) -> str:
            return f"{v:+.1f}" if v is not None else "-"

        lines.append(
            f"| {fn} | {_pct(a_on)} | {_pct(p_fix)} "
            f"| {_fmt_pp(a8_frz)} | {_fmt_pp(p_frz)} "
            f"| {_fmt_pp(a8_hld)} | {_fmt_pp(p_hld)} "
            f"| {_fmt_pp(a8_trm)} | {_fmt_pp(p_trm)} |"
        )
        contrib_summary[fn] = {
            "a8_freeze_pp": a8_frz,
            "post_freeze_pp": p_frz,
            "a8_hold_pp": a8_hld,
            "post_hold_pp": p_hld,
            "a8_trim_pp": a8_trm,
            "post_trim_pp": p_trm,
        }

    # 4. Vulnerable Start Boundaries (day1 focus)
    lines.extend([
        "",
        "## 4. Start Boundary Vulnerability Recovery (`day1` marginal success by x, y, yaw_deg)",
        "",
        "| Axis | Value | A8 A_sym_v8 on | Post A_sym_v8 fixed | Post A_sym_v8 fixed+rec | Post B_dr_v8 fixed | Post B_dr_v8 fixed+rec |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    boundary_summary: dict[str, dict[str, float | None]] = {}
    for axis, vals in [("x", xs), ("y", ys), ("yaw_deg", yaws)]:
        for v in vals:
            b_a8 = [r for r in a8_by_cell.get(("day1", "on"), []) if r[axis] == v]
            p_af = [r for r in by_cell.get(("A_sym_v8", "day1", "planA_fixed"), []) if r[axis] == v]
            p_ar = [r for r in by_cell.get(("A_sym_v8", "day1", "planA_fixed_recovery"), []) if r[axis] == v]
            p_bf = [r for r in by_cell.get(("B_dr_v8", "day1", "planA_fixed"), []) if r[axis] == v]
            p_br = [r for r in by_cell.get(("B_dr_v8", "day1", "planA_fixed_recovery"), []) if r[axis] == v]

            def _sr(sub: list[dict[str, Any]]) -> float | None:
                if not sub:
                    return None
                return round(sum(1 for r in sub if r["success"]) / len(sub), 4)

            def _sr_str(sub: list[dict[str, Any]]) -> str:
                if not sub:
                    return "-"
                cnt = sum(1 for r in sub if r["success"])
                return f"{cnt / len(sub) * 100.0:.1f}% ({cnt}/{len(sub)})"

            lines.append(
                f"| {axis} | {v} "
                f"| {_sr_str(b_a8)} "
                f"| {_sr_str(p_af)} "
                f"| {_sr_str(p_ar)} "
                f"| {_sr_str(p_bf)} "
                f"| {_sr_str(p_br)} |"
            )
            boundary_summary[f"{axis}={v}"] = {
                "a8_day1_on": _sr(b_a8),
                "post_A_fixed": _sr(p_af),
                "post_A_rec": _sr(p_ar),
                "post_B_fixed": _sr(p_bf),
                "post_B_rec": _sr(p_br),
            }

    # 5. A_sym_v8 vs B_dr_v8 Head-to-Head Comparison (Post-Fix)
    lines.extend([
        "",
        "## 5. Policy Comparison: A_sym_v8 vs B_dr_v8 (Post-Fix)",
        "",
        "| Fault | Config | N | A_sym_v8 Success | B_dr_v8 Success | Δ (B-A, %p) | A Drop | B Drop | A Push (mm) | B Push (mm) | A Max Stall (s) | B Max Stall (s) | A Rec/ep | B Rec/ep |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    policy_cmp: dict[str, Any] = {}
    for fn in B_FAULTS:
        for cn in B_CONFIGS:
            sa = stats.get(("A_sym_v8", fn, cn))
            sb = stats.get(("B_dr_v8", fn, cn))
            if not sa or not sb or sa["n"] == 0 or sb["n"] == 0:
                continue
            d_pp = (sb["success_rate"] - sa["success_rate"]) * 100.0
            lines.append(
                f"| {fn} | {cn} | {sa['n']} "
                f"| {_pct_cnt(sa, 'success_count', 'success_rate')} "
                f"| {_pct_cnt(sb, 'success_count', 'success_rate')} "
                f"| {d_pp:+.1f} "
                f"| {sa['drop_end_rate']*100:.1f}% "
                f"| {sb['drop_end_rate']*100:.1f}% "
                f"| {sa['mean_push_mm']:.2f} "
                f"| {sb['mean_push_mm']:.2f} "
                f"| {sa['mean_max_stall_s']:.2f} "
                f"| {sb['mean_max_stall_s']:.2f} "
                f"| {sa['mean_recovery_count']:.2f} "
                f"| {sb['mean_recovery_count']:.2f} |"
            )
            policy_cmp[f"{fn}__{cn}"] = {
                "A_sym_v8": round(sa["success_rate"], 4),
                "B_dr_v8": round(sb["success_rate"], 4),
                "delta_pp": round(d_pp, 1),
                "A_drop": round(sa["drop_end_rate"], 4),
                "B_drop": round(sb["drop_end_rate"], 4),
            }

    # 6. Failure Reason Distribution
    lines.extend([
        "",
        "## 6. Failure Reason Distribution (Post-Fix All Cells)",
        "",
        "| Policy | Fault | Config | N | Success | Stall/Timeout | Push/Outside | Dropped | Raw End Reasons |",
        "|---|---|---|---:|---:|---:|---:|---:|---|",
    ])
    for pol, fn, cn in build_cell_list():
        sub = by_cell.get((pol, fn, cn), [])
        if not sub:
            continue
        bc = bucket_counts(sub)
        n = len(sub)
        raw = stats[(pol, fn, cn)]["end_reasons"]
        lines.append(
            f"| {pol} | {fn} | {cn} | {n} "
            f"| {bc['success']} ({bc['success']/n*100:.1f}%) "
            f"| {bc['stall_or_timeout']} ({bc['stall_or_timeout']/n*100:.1f}%) "
            f"| {bc['push_or_outside']} ({bc['push_or_outside']/n*100:.1f}%) "
            f"| {bc['dropped']} ({bc['dropped']/n*100:.1f}%) "
            f"| `{raw}` |"
        )

    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")

    return {
        "cell_stats": stats,
        "before_after_summary": before_after_summary,
        "contrib_summary": contrib_summary,
        "boundary_summary": boundary_summary,
        "policy_cmp": policy_cmp,
        "xs": xs,
        "ys": ys,
        "yaws": yaws,
    }


def _plot_xy_grid(
    ax: plt.Axes,
    cell_rows: list[dict[str, Any]],
    xs: list[float],
    ys: list[float],
    title: str,
) -> None:
    mat = np.full((len(ys), len(xs)), np.nan, dtype=float)
    cnt = np.zeros((len(ys), len(xs)), dtype=int)
    suc = np.zeros((len(ys), len(xs)), dtype=int)
    for yi, yv in enumerate(ys):
        for xi, xv in enumerate(xs):
            sub = [r for r in cell_rows if round(float(r["x"]), 4) == xv and round(float(r["y"]), 4) == yv]
            if sub:
                cnt[yi, xi] = len(sub)
                suc[yi, xi] = sum(1 for r in sub if r["success"])
                mat[yi, xi] = suc[yi, xi] / cnt[yi, xi] * 100.0
    ax.imshow(mat, vmin=0.0, vmax=100.0, cmap="RdYlGn", aspect="auto", origin="lower")
    ax.set_xticks(range(len(xs)))
    ax.set_xticklabels([f"{v:.2f}" for v in xs], fontsize=8)
    ax.set_yticks(range(len(ys)))
    ax.set_yticklabels([f"{v:+.2f}" for v in ys], fontsize=8)
    ax.set_xlabel("start x [m]", fontsize=8)
    ax.set_ylabel("start y [m]", fontsize=8)
    ax.set_title(title, fontsize=9, fontweight="bold")
    for yi in range(len(ys)):
        for xi in range(len(xs)):
            if cnt[yi, xi] > 0:
                val = mat[yi, xi]
                txt_color = "white" if val < 25.0 else "black"
                ax.text(
                    xi, yi, f"{val:.0f}%\n({suc[yi, xi]}/{cnt[yi, xi]})",
                    ha="center", va="center", fontsize=7.5, color=txt_color, fontweight="bold",
                )


def generate_before_after_heatmap(rows: list[dict[str, Any]], out_dir: Path) -> Path:
    by_cell: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_cell[(str(r["policy"]), str(r["fault_name"]), str(r["config_name"]))].append(r)

    a8_by_cell, _ = _load_a8_before()

    xs = sorted({round(float(r["x"]), 4) for r in rows})
    ys = sorted({round(float(r["y"]), 4) for r in rows})

    fig = plt.figure(figsize=(16.5, 8.2))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.55, 1.0, 1.0], wspace=0.28, hspace=0.34)

    # Left panel: Fault × Config Before/After Success Matrix
    ax_mat = fig.add_subplot(gs[:, 0])
    col_specs = [
        ("A8 off", "A8", "off"),
        ("A8 on", "A8", "on"),
        ("Post A\nfixed", "A_sym_v8", "planA_fixed"),
        ("Post A\nfixed+rec", "A_sym_v8", "planA_fixed_recovery"),
        ("Post B\nfixed", "B_dr_v8", "planA_fixed"),
        ("Post B\nfixed+rec", "B_dr_v8", "planA_fixed_recovery"),
    ]
    mat = np.full((len(A_FAULTS), len(col_specs)), np.nan, dtype=float)
    for ri, fn in enumerate(A_FAULTS):
        for ci, (_, src, cn) in enumerate(col_specs):
            sub = a8_by_cell.get((fn, cn), []) if src == "A8" else by_cell.get((src, fn, cn), [])
            if sub:
                mat[ri, ci] = sum(1 for r in sub if r["success"]) / len(sub) * 100.0

    cmap = plt.get_cmap("RdYlGn").copy()
    cmap.set_bad(color="#eeeeee")
    ax_mat.imshow(mat, vmin=0.0, vmax=100.0, cmap=cmap, aspect="auto")
    ax_mat.set_xticks(range(len(col_specs)))
    ax_mat.set_xticklabels([c[0] for c in col_specs], fontsize=8.5)
    ax_mat.set_yticks(range(len(A_FAULTS)))
    ax_mat.set_yticklabels(A_FAULTS, fontsize=9)
    for ri in range(len(A_FAULTS)):
        for ci in range(len(col_specs)):
            val = mat[ri, ci]
            if np.isnan(val):
                ax_mat.text(ci, ri, "-", ha="center", va="center", fontsize=8.5, color="#888888")
            else:
                txt_color = "white" if val < 25.0 else "black"
                ax_mat.text(ci, ri, f"{val:.1f}%", ha="center", va="center", fontsize=8.5, color=txt_color, fontweight="bold")
    ax_mat.axvline(1.5, color="black", lw=1.2, ls="--")
    ax_mat.axvline(3.5, color="black", lw=1.2, ls=":")
    ax_mat.axhline(4.5, color="black", lw=1.0, ls="--")
    ax_mat.set_title("Success Rate (%) Matrix: Before (A8) vs After (Post-Fix)", fontsize=10.5, fontweight="bold")

    # Right 2×2 panels: day1 Start (x, y) heatmaps
    xy_panels = [
        (gs[0, 1], a8_by_cell.get(("day1", "on"), []), "Before: A8 day1 + on"),
        (gs[0, 2], by_cell.get(("A_sym_v8", "day1", "planA_fixed"), []), "After: A_sym_v8 day1 + planA_fixed"),
        (gs[1, 1], by_cell.get(("A_sym_v8", "day1", "planA_fixed_recovery"), []), "After: A_sym_v8 day1 + fixed + recovery"),
        (gs[1, 2], by_cell.get(("B_dr_v8", "day1", "planA_fixed_recovery"), []), "After: B_dr_v8 day1 + fixed + recovery"),
    ]
    for slot, sub, title in xy_panels:
        ax = fig.add_subplot(slot)
        sr = (sum(1 for r in sub if r["success"]) / len(sub) * 100.0) if sub else 0.0
        _plot_xy_grid(ax, sub, xs, ys, f"{title}\n(overall {sr:.1f}%, n={len(sub)})")

    fig.suptitle("I9 Post-Fix Fault Matrix Verification: Before vs After & Policy Comparison", fontsize=12.5, fontweight="bold")
    out_png = out_dir / "before_after_heatmap.png"
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_png


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="빠른 검증 모드: start (0.300,0,0), seed 2")
    ap.add_argument("--resume", action="store_true", help="기존 results.jsonl 이어서 실행")
    ap.add_argument("--workers", type=int, default=8, help="병렬 워커 수 (기본 8)")
    ap.add_argument("--reduced-yaw", action="store_true", help="yaw 를 {0, 45} 로 축소")
    ap.add_argument("--seeds", type=int, nargs="+", default=None, help="시드 목록 (기본 0 1 2)")
    ap.add_argument("--report-only", action="store_true", help="기존 results.jsonl 로 표·그림만 재생성")
    ap.add_argument("--out", default=str(OUT_DIR))
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / "results.jsonl"

    t0 = time.perf_counter()
    existing_rows: list[dict[str, Any]] = load_jsonl(jsonl_path) if (args.resume or args.report_only) else []
    done_keys = {_task_key(r) for r in existing_rows}

    if args.report_only:
        all_rows = existing_rows
    else:
        tasks = build_tasks(quick=args.quick, reduced_yaw=args.reduced_yaw, seeds=args.seeds)
        if args.resume:
            pending = [t for t in tasks if _task_key(t) not in done_keys]
            mode = "a"
        else:
            pending = tasks
            mode = "w"
            existing_rows = []
            done_keys.clear()

        print(
            f"[verify_matrix_post] total_tasks={len(tasks)}, pending={len(pending)}, "
            f"workers={args.workers}, quick={args.quick}, resume={args.resume}",
            flush=True,
        )

        new_rows: list[dict[str, Any]] = []
        if pending:
            with jsonl_path.open(mode, encoding="utf-8") as jf:
                if args.workers <= 1:
                    _worker_init()
                    for idx, task in enumerate(pending, 1):
                        row = _run_task(task)
                        jf.write(json.dumps(row, ensure_ascii=False) + "\n")
                        jf.flush()
                        new_rows.append(row)
                        if idx % 20 == 0 or idx == len(pending):
                            print(f"  progress: {idx}/{len(pending)} ({time.perf_counter()-t0:.1f}s)", flush=True)
                else:
                    with concurrent.futures.ProcessPoolExecutor(
                        max_workers=args.workers,
                        initializer=_worker_init,
                    ) as ex:
                        futs = [ex.submit(_run_task, task) for task in pending]
                        for idx, fut in enumerate(concurrent.futures.as_completed(futs), 1):
                            row = fut.result()
                            jf.write(json.dumps(row, ensure_ascii=False) + "\n")
                            jf.flush()
                            new_rows.append(row)
                            if idx % 50 == 0 or idx == len(pending):
                                print(f"  progress: {idx}/{len(pending)} ({time.perf_counter()-t0:.1f}s)", flush=True)

        all_rows = existing_rows + new_rows

    elapsed = time.perf_counter() - t0
    summary = write_table_md(
        all_rows,
        out_dir / "table.md",
        {"quick": args.quick, "elapsed_s": elapsed},
    )
    out_png = generate_before_after_heatmap(all_rows, out_dir)
    print(f"[verify_matrix_post] done {len(all_rows)} rows in {elapsed:.1f}s -> {out_dir}", flush=True)
    print(f"[verify_matrix_post] heatmap: {out_png.name}", flush=True)
    print(f"[verify_matrix_post] contrib_summary: {summary['contrib_summary']}", flush=True)


if __name__ == "__main__":
    main()
