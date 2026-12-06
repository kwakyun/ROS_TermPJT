"""블랙박스 결함 매트릭스 시험 러너 (결함 조건 × Plan A 보정 구성 × 시작 위치).

실행:
  python -m tools.sim_fault_matrix --quick --workers 8
  python -m tools.sim_fault_matrix --workers 8
  python -m tools.sim_fault_matrix --resume --workers 8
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
from tools.sim_faults import PRESETS, run_episode

OUT_DIR = ROOT / "reports" / "fault_matrix"

# 08_fault_matrix.yaml: starts & seeds
FULL_X = [0.270, 0.300, 0.330]
FULL_Y = [-0.060, 0.000, 0.060]
FULL_YAW_DEG = [0, 30, 45]
FULL_SEEDS = [0, 1, 2]

QUICK_STARTS = [(0.300, 0.000, 0)]
QUICK_SEEDS = [0, 1]

# RealRunnerAdapter 파라미터 조합 (real.yaml["runner"] 기준 오버라이드)
CONFIGS: dict[str, dict[str, Any]] = {
    "off": {"trim_ki": 0.0, "freeze_vision_dist_m": 0.0, "close_hold_q_rad": None},
    "on": {},
    "on_no_trim": {"trim_ki": 0.0},
    "on_no_freeze": {"freeze_vision_dist_m": 0.0},
    "on_no_hold": {"close_hold_q_rad": None},
}


def build_fault_specs() -> dict[str, dict[str, Any]]:
    """08_fault_matrix.yaml 의 단독/조합 결함 사전 정의.

    주의: sim_faults.PRESETS['ideal'] 에 'bias_max_m': 0.0 이 들어 있어
    run_episode() 내부 merge 시 occlusion_model.yaml 의 bias_max_m 을 덮어쓴다.
    가림 프로파일('real', 'sim_render')이나 bias_max_mm 을 쓸 때는 'bias_max_m': None 을 명시한다.
    """
    ideal = dict(PRESETS["ideal"])
    day1 = dict(PRESETS["day1"])
    day1["bias_max_m"] = None  # occlusion_model.yaml(real: 0.0101 m) 그대로 사용

    day1_no_occ = dict(day1)
    day1_no_occ["occlusion"] = "none"
    day1_no_occ["bias_max_m"] = 0.0

    day1_no_servo = dict(day1)
    day1_no_servo["deadband_rad"] = 0.0

    return {
        # 단독 결함 (하나씩만 켜고 나머지는 ideal; 0/none/default 기준선은 ideal 로 통합)
        "ideal": {
            "group": "single",
            "factor": "baseline",
            "level": "ideal",
            "faults": ideal,
        },
        "occ_sim_render": {
            "group": "single",
            "factor": "occlusion",
            "level": "sim_render",
            "faults": {**ideal, "occlusion": "sim_render", "bias_max_m": None},
        },
        "occ_real": {
            "group": "single",
            "factor": "occlusion",
            "level": "real",
            "faults": {**ideal, "occlusion": "real", "bias_max_m": None},
        },
        "bias_5mm": {
            "group": "single",
            "factor": "bias_max_mm",
            "level": "5",
            "faults": {
                **ideal,
                "occlusion": "none",
                "bias_start_m": 0.0339,
                "loss_dist_m": 0.0,
                "bias_max_m": None,
                "bias_max_mm": 5,
                "bias_dir": "+x",
            },
        },
        "bias_10mm": {
            "group": "single",
            "factor": "bias_max_mm",
            "level": "10",
            "faults": {
                **ideal,
                "occlusion": "none",
                "bias_start_m": 0.0339,
                "loss_dist_m": 0.0,
                "bias_max_m": None,
                "bias_max_mm": 10,
                "bias_dir": "+x",
            },
        },
        "deadband_0.02": {
            "group": "single",
            "factor": "deadband_rad",
            "level": "0.02",
            "faults": {**ideal, "deadband_rad": 0.02},
        },
        "deadband_0.04": {
            "group": "single",
            "factor": "deadband_rad",
            "level": "0.04",
            "faults": {**ideal, "deadband_rad": 0.04},
        },
        "close_1.2s": {
            "group": "single",
            "factor": "gripper_close_s",
            "level": "1.2",
            "faults": {**ideal, "close_time_s": 1.2},
        },
        # 조합 결함
        "day1": {
            "group": "combo",
            "factor": "combo",
            "level": "day1",
            "faults": day1,
        },
        "day1_no_occ": {
            "group": "combo",
            "factor": "combo",
            "level": "day1_no_occ",
            "faults": day1_no_occ,
        },
        "day1_no_servo": {
            "group": "combo",
            "factor": "combo",
            "level": "day1_no_servo",
            "faults": day1_no_servo,
        },
    }


FAULT_SPECS = build_fault_specs()
SINGLE_FAULTS = [k for k, v in FAULT_SPECS.items() if v["group"] == "single"]
COMBO_FAULTS = [k for k, v in FAULT_SPECS.items() if v["group"] == "combo"]
SINGLE_CONFIGS = ["off", "on"]
COMBO_CONFIGS = ["off", "on", "on_no_trim", "on_no_freeze", "on_no_hold"]


def _task_key(row: dict[str, Any]) -> tuple[str, str, float, float, int, int]:
    return (
        str(row["fault_name"]),
        str(row["config_name"]),
        round(float(row["x"]), 4),
        round(float(row["y"]), 4),
        int(row["yaw_deg"]),
        int(row["seed"]),
    )


def _worker_init() -> None:
    try:
        import torch
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
    except Exception:
        pass


def _run_task(task: dict[str, Any]) -> dict[str, Any]:
    fault_name = task["fault_name"]
    config_name = task["config_name"]
    spec = FAULT_SPECS[fault_name]
    res = run_episode(
        run=task["run"],
        faults=spec["faults"],
        adapter_cfg=CONFIGS[config_name],
        start=(task["x"], task["y"], math.radians(task["yaw_deg"])),
        seed=task["seed"],
    )
    return {
        "fault_group": spec["group"],
        "fault_name": fault_name,
        "config_name": config_name,
        "cell_id": f"{fault_name}__{config_name}",
        "x": round(float(task["x"]), 4),
        "y": round(float(task["y"]), 4),
        "yaw_deg": int(task["yaw_deg"]),
        **res,
    }


def build_tasks(
    run: str,
    quick: bool,
    reduced_yaw: bool,
) -> list[dict[str, Any]]:
    if quick:
        starts = QUICK_STARTS
        seeds = QUICK_SEEDS
    else:
        yaws = [0, 45] if reduced_yaw else FULL_YAW_DEG
        starts = [(x, y, yaw) for x in FULL_X for y in FULL_Y for yaw in yaws]
        seeds = FULL_SEEDS

    tasks: list[dict[str, Any]] = []
    pairs: list[tuple[str, str]] = (
        [(fn, cn) for fn in SINGLE_FAULTS for cn in SINGLE_CONFIGS]
        + [(fn, cn) for fn in COMBO_FAULTS for cn in COMBO_CONFIGS]
    )
    for fn, cn in pairs:
        for sx, sy, syaw in starts:
            for sd in seeds:
                tasks.append({
                    "run": run,
                    "fault_name": fn,
                    "config_name": cn,
                    "x": sx,
                    "y": sy,
                    "yaw_deg": syaw,
                    "seed": sd,
                })
    return tasks


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows


def summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"n": 0}
    succ = sum(1 for r in rows if r["success"])
    fg = sum(1 for r in rows if r["first_grasp_success"])
    reasons: dict[str, int] = {}
    for r in rows:
        er = str(r["end_reason"])
        reasons[er] = reasons.get(er, 0) + 1
    fc_times = [r["first_close_t"] for r in rows if r["first_close_t"] is not None]
    succ_times = [r["time_to_success_s"] for r in rows if r["time_to_success_s"] is not None]
    return {
        "n": n,
        "success_count": succ,
        "success_rate": succ / n,
        "first_grasp_count": fg,
        "first_grasp_rate": fg / n,
        "mean_retry": float(np.mean([r["retry_count"] for r in rows])),
        "mean_max_stall_s": float(np.mean([r["max_stall_s"] for r in rows])),
        "mean_stall_time_s": float(np.mean([r["stall_time_s"] for r in rows])),
        "mean_push_mm": float(np.mean([r["cube_push_mm"] for r in rows])),
        "mean_visible": float(np.mean([r["visible_fraction"] for r in rows])),
        "mean_first_close_t": float(np.mean(fc_times)) if fc_times else None,
        "mean_time_to_success_s": float(np.mean(succ_times)) if succ_times else None,
        "end_reasons": reasons,
    }


def _reason_bucket(reason: str) -> str:
    if reason == "success":
        return "success"
    if reason in ("out_of_area", "outside_goal"):
        return "push_or_outside"
    if reason == "dropped":
        return "dropped"
    return "stall_or_timeout"  # grasp_fail, lift_fail, timeout_carrying, timeout_not_released


def bucket_counts(rows: list[dict[str, Any]]) -> dict[str, int]:
    out = {"success": 0, "push_or_outside": 0, "stall_or_timeout": 0, "dropped": 0}
    for r in rows:
        b = _reason_bucket(str(r["end_reason"]))
        out[b] += 1
    return out


def write_table_md(rows: list[dict[str, Any]], out_md: Path, meta: dict[str, Any]) -> dict[str, Any]:
    by_cell: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_cell[(r["fault_name"], r["config_name"])].append(r)

    cell_stats = {k: summarize_rows(v) for k, v in by_cell.items()}

    def _fmt_cell(fn: str, cn: str, label: str | None = None) -> str:
        s = cell_stats.get((fn, cn))
        name = label or fn
        if not s or s["n"] == 0:
            return f"| {name} | {cn} | 0 | - | - | - | - | - | - | - |"
        return (
            f"| {name} | {cn} | {s['n']} "
            f"| {s['success_rate']*100:.1f}% ({s['success_count']}/{s['n']}) "
            f"| {s['first_grasp_rate']*100:.1f}% "
            f"| {s['mean_retry']:.2f} "
            f"| {s['mean_max_stall_s']:.2f} "
            f"| {s['mean_push_mm']:.2f} "
            f"| {s['mean_visible']*100:.1f}% "
            f"| `{s['end_reasons']}` |"
        )

    ideal_off = cell_stats.get(("ideal", "off"), {}).get("success_rate", 0.0)
    ideal_on = cell_stats.get(("ideal", "on"), {}).get("success_rate", 0.0)

    # 1. 단독 결함 영향 순위 (off 기준 ideal_off 대비 하락폭)
    single_rank_rows = []
    for fn in SINGLE_FAULTS:
        if fn == "ideal":
            continue
        s_off = cell_stats.get((fn, "off"))
        s_on = cell_stats.get((fn, "on"))
        if not s_off:
            continue
        drop_off_pp = (ideal_off - s_off["success_rate"]) * 100.0
        rec_on_pp = ((s_on["success_rate"] - s_off["success_rate"]) * 100.0) if s_on else 0.0
        single_rank_rows.append((drop_off_pp, fn, s_off, s_on, rec_on_pp))
    single_rank_rows.sort(key=lambda x: x[0], reverse=True)

    # 2. Plan A 기능 기여도 (combo 기준 on 대비 on_no_X 하락폭)
    ablation_features = [("trim", "on_no_trim"), ("freeze", "on_no_freeze"), ("hold", "on_no_hold")]
    plan_a_contrib: dict[str, dict[str, float]] = {}
    for fn in COMBO_FAULTS:
        on_rate = cell_stats.get((fn, "on"), {}).get("success_rate", 0.0)
        plan_a_contrib[fn] = {}
        for feat, cfg_k in ablation_features:
            sub_rate = cell_stats.get((fn, cfg_k), {}).get("success_rate", 0.0)
            plan_a_contrib[fn][feat] = round((on_rate - sub_rate) * 100.0, 1)

    # 3. 시작 위치 경계 취약 구간
    xs = sorted({round(float(r["x"]), 4) for r in rows})
    ys = sorted({round(float(r["y"]), 4) for r in rows})
    yaws = sorted({int(r["yaw_deg"]) for r in rows})

    lines: list[str] = [
        "# Fault Matrix Results (A8)",
        "",
        f"- Total episodes: `{len(rows)}` | Run: `{meta.get('run', 'A_sym_v8')}` | Quick: `{meta.get('quick', False)}` | Elapsed: `{meta.get('elapsed_s', 0):.1f} s`",
        f"- Starts: x={xs}, y={ys}, yaw_deg={yaws}",
        f"- Note: `bias_max_mm` 단독 시험은 `bias_start_m=0.0339`, `loss_dist_m=0.0`, `bias_dir=+x` 로 소실 없이 편향만 주입함. "
        f"`occ_real`, `occ_sim_render`, `day1`, `day1_no_servo` 는 `bias_max_m=None` 을 명시해 `occlusion_model.yaml` 값을 그대로 반영함.",
        "",
        "## 1. Single Faults × {off, on}",
        "",
        "| Fault | Config | N | Success | 1st Grasp | Retry | Max Stall (s) | Push (mm) | Visible | End Reasons |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    single_display = [
        ("ideal", "ideal (none / bias=0 / db=0 / default)"),
        ("occ_sim_render", "occlusion=sim_render"),
        ("occ_real", "occlusion=real"),
        ("bias_5mm", "bias_max_mm=5"),
        ("bias_10mm", "bias_max_mm=10"),
        ("deadband_0.02", "deadband_rad=0.02"),
        ("deadband_0.04", "deadband_rad=0.04"),
        ("close_1.2s", "gripper_close_s=1.2"),
    ]
    for fn, label in single_display:
        for cn in SINGLE_CONFIGS:
            lines.append(_fmt_cell(fn, cn, label=label))

    lines.extend([
        "",
        "## 2. Combo Faults × 5 Plan A Configs",
        "",
        "| Fault | Config | N | Success | 1st Grasp | Retry | Max Stall (s) | Push (mm) | Visible | End Reasons |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ])
    for fn in COMBO_FAULTS:
        for cn in COMBO_CONFIGS:
            lines.append(_fmt_cell(fn, cn))

    lines.extend([
        "",
        "## 3. Single Fault Impact Ranking (vs ideal+off)",
        "",
        f"- Baseline `ideal + off`: **{ideal_off*100:.1f}%** | `ideal + on`: **{ideal_on*100:.1f}%**",
        "",
        "| Rank | Fault | off Success | Drop vs ideal+off (%p) | on Success | Plan A Recovery (%p) | off Max Stall (s) | off Push (mm) |",
        "|---:|---|---:|---:|---:|---:|---:|---:|",
    ])
    for idx, (drop_pp, fn, s_off, s_on, rec_pp) in enumerate(single_rank_rows, 1):
        on_str = f"{s_on['success_rate']*100:.1f}%" if s_on else "-"
        lines.append(
            f"| {idx} | {fn} | {s_off['success_rate']*100:.1f}% | {drop_pp:.1f} | {on_str} | {rec_pp:+.1f} "
            f"| {s_off['mean_max_stall_s']:.2f} | {s_off['mean_push_mm']:.2f} |"
        )

    lines.extend([
        "",
        "## 4. Plan A Feature Contribution (on - on_no_X, %p)",
        "",
        "| Combo Fault | off | on | on_no_trim (drop %p) | on_no_freeze (drop %p) | on_no_hold (drop %p) |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for fn in COMBO_FAULTS:
        r_off = cell_stats.get((fn, "off"), {}).get("success_rate", 0.0) * 100.0
        r_on = cell_stats.get((fn, "on"), {}).get("success_rate", 0.0) * 100.0
        r_nt = cell_stats.get((fn, "on_no_trim"), {}).get("success_rate", 0.0) * 100.0
        r_nf = cell_stats.get((fn, "on_no_freeze"), {}).get("success_rate", 0.0) * 100.0
        r_nh = cell_stats.get((fn, "on_no_hold"), {}).get("success_rate", 0.0) * 100.0
        lines.append(
            f"| {fn} | {r_off:.1f}% | {r_on:.1f}% "
            f"| {r_nt:.1f}% ({plan_a_contrib[fn]['trim']:+.1f}) "
            f"| {r_nf:.1f}% ({plan_a_contrib[fn]['freeze']:+.1f}) "
            f"| {r_nh:.1f}% ({plan_a_contrib[fn]['hold']:+.1f}) |"
        )

    lines.extend([
        "",
        "## 5. Start Boundary Vulnerability (marginal success by x, y, yaw_deg)",
        "",
        "| Axis | Value | ideal+off | occ_real+off | deadband_0.02+off | day1+off | day1+on | day1_no_servo+off |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    focus_cells = [
        ("ideal", "off"),
        ("occ_real", "off"),
        ("deadband_0.02", "off"),
        ("day1", "off"),
        ("day1", "on"),
        ("day1_no_servo", "off"),
    ]
    for axis, vals in [("x", xs), ("y", ys), ("yaw_deg", yaws)]:
        for v in vals:
            cols = []
            for fn, cn in focus_cells:
                sub = [r for r in by_cell.get((fn, cn), []) if r[axis] == v]
                if sub:
                    sr = sum(1 for r in sub if r["success"]) / len(sub) * 100.0
                    cols.append(f"{sr:.1f}%")
                else:
                    cols.append("-")
            lines.append(f"| {axis} | {v} | " + " | ".join(cols) + " |")

    lines.extend([
        "",
        "## 6. Failure Reason Distribution (end_reason & grouped buckets)",
        "",
        "| Cell | N | Success | Stall/Timeout (`grasp_fail`/`lift_fail`/`timeout_*`) | Push/Outside (`out_of_area`/`outside_goal`) | Dropped (`dropped`) | Raw Breakdown |",
        "|---|---:|---:|---:|---:|---:|---|",
    ])
    for fn, cn in [(f, c) for f in SINGLE_FAULTS for c in SINGLE_CONFIGS] + [(f, c) for f in COMBO_FAULTS for c in COMBO_CONFIGS]:
        sub = by_cell.get((fn, cn), [])
        if not sub:
            continue
        bc = bucket_counts(sub)
        n = len(sub)
        raw = cell_stats[(fn, cn)]["end_reasons"]
        lines.append(
            f"| {fn}__{cn} | {n} "
            f"| {bc['success']} ({bc['success']/n*100:.1f}%) "
            f"| {bc['stall_or_timeout']} ({bc['stall_or_timeout']/n*100:.1f}%) "
            f"| {bc['push_or_outside']} ({bc['push_or_outside']/n*100:.1f}%) "
            f"| {bc['dropped']} ({bc['dropped']/n*100:.1f}%) "
            f"| `{raw}` |"
        )

    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")

    return {
        "cell_stats": cell_stats,
        "single_ranking": [
            {"fault": fn, "drop_pp": round(d, 1), "off_rate": round(so["success_rate"], 4), "on_rate": round(son["success_rate"], 4) if son else None}
            for d, fn, so, son, _ in single_rank_rows
        ],
        "plan_a_contrib": plan_a_contrib,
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
    ax.set_title(title, fontsize=9)
    for yi in range(len(ys)):
        for xi in range(len(xs)):
            if cnt[yi, xi] > 0:
                val = mat[yi, xi]
                txt_color = "black" if 25.0 <= val <= 80.0 else "white" if val < 25.0 else "black"
                ax.text(
                    xi, yi, f"{val:.0f}%\n({suc[yi, xi]}/{cnt[yi, xi]})",
                    ha="center", va="center", fontsize=7.5, color=txt_color, fontweight="bold",
                )


def generate_heatmaps(rows: list[dict[str, Any]], out_dir: Path) -> list[Path]:
    by_cell: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_cell[(r["fault_name"], r["config_name"])].append(r)

    xs = sorted({round(float(r["x"]), 4) for r in rows})
    ys = sorted({round(float(r["y"]), 4) for r in rows})
    yaws = sorted({int(r["yaw_deg"]) for r in rows})
    created: list[Path] = []

    # 1) heatmap_start_xy.png: 주요 (fault, config) 별 (x, y) 성공률 히트맵
    panels = [
        ("ideal", "off", "ideal + off"),
        ("occ_real", "off", "occ_real + off"),
        ("deadband_0.02", "off", "deadband_0.02 + off"),
        ("deadband_0.04", "off", "deadband_0.04 + off"),
        ("day1", "off", "day1 + off"),
        ("day1", "on", "day1 + on (Plan A)"),
        ("day1", "on_no_trim", "day1 + on_no_trim"),
        ("day1_no_servo", "off", "day1_no_servo + off"),
        ("day1_no_occ", "on", "day1_no_occ + on"),
    ]
    fig, axes = plt.subplots(3, 3, figsize=(11.5, 9.5))
    for ax, (fn, cn, title) in zip(axes.flat, panels):
        sub = by_cell.get((fn, cn), [])
        sr = (sum(1 for r in sub if r["success"]) / len(sub) * 100.0) if sub else 0.0
        _plot_xy_grid(ax, sub, xs, ys, f"{title}\n(overall {sr:.1f}%)")
    fig.suptitle("Start (x, y) Success Rate by Fault & Plan A Config", fontsize=12, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    p1 = out_dir / "heatmap_start_xy.png"
    plt.savefig(p1, dpi=150)
    plt.close(fig)
    created.append(p1)

    # 2) heatmap_start_yaw.png: 시작 yaw 별 (x, y) 성공률
    yaw_cells = [
        ("ideal", "off", "ideal + off"),
        ("day1", "on", "day1 + on"),
        ("day1_no_servo", "off", "day1_no_servo + off"),
        ("occ_real", "off", "occ_real + off"),
    ]
    fig, axes = plt.subplots(len(yaw_cells), len(yaws), figsize=(3.6 * len(yaws) + 1.2, 2.8 * len(yaw_cells) + 0.8), squeeze=False)
    for ri, (fn, cn, label) in enumerate(yaw_cells):
        for ci, yw in enumerate(yaws):
            sub = [r for r in by_cell.get((fn, cn), []) if int(r["yaw_deg"]) == yw]
            _plot_xy_grid(axes[ri, ci], sub, xs, ys, f"{label} | yaw={yw}°")
    fig.suptitle("Start (x, y) × Yaw Success Rate Breakdown", fontsize=12, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    p2 = out_dir / "heatmap_start_yaw.png"
    plt.savefig(p2, dpi=150)
    plt.close(fig)
    created.append(p2)

    # 3) heatmap_matrix_overview.png: 결함 × 보정 구성 전체 성공률 매트릭스
    all_faults = SINGLE_FAULTS + COMBO_FAULTS
    all_cfgs = COMBO_CONFIGS
    mat = np.full((len(all_faults), len(all_cfgs)), np.nan, dtype=float)
    for ri, fn in enumerate(all_faults):
        for ci, cn in enumerate(all_cfgs):
            sub = by_cell.get((fn, cn), [])
            if sub:
                mat[ri, ci] = sum(1 for r in sub if r["success"]) / len(sub) * 100.0
    fig, ax = plt.subplots(figsize=(8.2, 6.8))
    cmap = plt.get_cmap("RdYlGn").copy()
    cmap.set_bad(color="#eeeeee")
    ax.imshow(mat, vmin=0.0, vmax=100.0, cmap=cmap, aspect="auto")
    ax.set_xticks(range(len(all_cfgs)))
    ax.set_xticklabels(all_cfgs, fontsize=9)
    ax.set_yticks(range(len(all_faults)))
    ax.set_yticklabels(all_faults, fontsize=9)
    for ri, fn in enumerate(all_faults):
        for ci, cn in enumerate(all_cfgs):
            sub = by_cell.get((fn, cn), [])
            if sub:
                val = mat[ri, ci]
                txt_color = "white" if val < 25.0 else "black"
                ax.text(ci, ri, f"{val:.1f}%", ha="center", va="center", fontsize=8.5, color=txt_color, fontweight="bold")
            else:
                ax.text(ci, ri, "-", ha="center", va="center", fontsize=8.5, color="#888888")
    ax.axhline(len(SINGLE_FAULTS) - 0.5, color="black", lw=1.2, ls="--")
    ax.set_title("Fault × Plan A Config Success Rate Matrix (%)", fontsize=11, fontweight="bold")
    plt.tight_layout()
    p3 = out_dir / "heatmap_matrix_overview.png"
    plt.savefig(p3, dpi=150)
    plt.close(fig)
    created.append(p3)

    return created


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="빠른 검증 모드: start (0.300,0,0), seed 2")
    ap.add_argument("--resume", action="store_true", help="기존 results.jsonl 이어서 실행")
    ap.add_argument("--workers", type=int, default=8, help="병렬 워커 수 (기본 8)")
    ap.add_argument("--reduced-yaw", action="store_true", help="yaw 를 {0, 45} 로 축소")
    ap.add_argument("--report-only", action="store_true", help="기존 results.jsonl 로 표·그림만 재생성")
    ap.add_argument("--run", default="A_sym_v8")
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
        tasks = build_tasks(args.run, quick=args.quick, reduced_yaw=args.reduced_yaw)
        if args.resume:
            pending = [t for t in tasks if _task_key(t) not in done_keys]
            mode = "a"
        else:
            pending = tasks
            mode = "w"
            existing_rows = []
            done_keys.clear()

        print(
            f"[sim_fault_matrix] total_tasks={len(tasks)}, pending={len(pending)}, "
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

        # quick 모드나 재개 시에도 현재 태스크 집합에 해당하는 행만 혹은 전체 행 사용
        all_rows = existing_rows + new_rows

    elapsed = time.perf_counter() - t0
    summary = write_table_md(
        all_rows,
        out_dir / "table.md",
        {"run": args.run, "quick": args.quick, "elapsed_s": elapsed},
    )
    heatmaps = generate_heatmaps(all_rows, out_dir)
    print(f"[sim_fault_matrix] done {len(all_rows)} rows in {elapsed:.1f}s -> {out_dir}", flush=True)
    print(f"[sim_fault_matrix] heatmaps: {[p.name for p in heatmaps]}", flush=True)
    print(f"[sim_fault_matrix] plan_a_contrib: {summary['plan_a_contrib']}", flush=True)


if __name__ == "__main__":
    main()
