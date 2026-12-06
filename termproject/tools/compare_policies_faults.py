"""A_sym_v8 vs B_dr_v8 결함 내성 공정 비교 러너.

실행:
  python -m tools.compare_policies_faults --quick --workers 8
  python -m tools.compare_policies_faults --workers 8
  python -m tools.compare_policies_faults --resume --workers 8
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
from tools.sim_faults import run_episode

OUT_DIR = ROOT / "reports" / "policy_compare"

POLICIES = ["A_sym_v8", "B_dr_v8"]
FAULT_ORDER = ["ideal", "occ_real", "bias_10mm", "deadband_0.02", "day1_no_servo", "day1"]
CONFIG_ORDER = ["off", "on"]

FULL_X = [0.270, 0.300, 0.330]
FULL_Y = [-0.060, 0.000, 0.060]
FULL_YAW_DEG = [0, 45]
FULL_SEEDS = [0, 1]

QUICK_STARTS = [(0.300, 0.000, 0)]
QUICK_SEEDS = [0, 1]

# Wave 1 병렬 실행 중 real/config/real.yaml 변경에 영향받지 않도록
# 기존 Plan A(A8 기준) off/on 파라미터를 명시적 dict 로 고정
BASE_PLAN_A_RUNNER: dict[str, Any] = {
    "rate_hz": 20.0,
    "cube_timeout_s": 0.25,
    "joint_timeout_s": 0.3,
    "max_target_jump_rad": 0.35,
    "ready_step_rad": 0.15,
    "gripper_offset_rad": 0.07,
    "gripper_open_boost_rad": 0.0,
    "trim_ki": 4.5,
    "trim_max_rad": 0.14,
    "trim_deadzone_rad": 0.002,
    "freeze_vision_dist_m": 0.06,
    "freeze_vision_max_z_m": 0.065,
    "close_hold_q_rad": 0.20,
    "close_hold_max_s": 1.3,
    "close_hold_stall_s": 0.25,
    "time_limit_s": 30.0,
}

CONFIGS: dict[str, dict[str, Any]] = {
    "off": {
        **BASE_PLAN_A_RUNNER,
        "trim_ki": 0.0,
        "freeze_vision_dist_m": 0.0,
        "close_hold_q_rad": None,
    },
    "on": {
        **BASE_PLAN_A_RUNNER,
    },
}


def build_fault_specs() -> dict[str, dict[str, Any]]:
    """6종 결함 조건을 명시적 dict 로 고정 (sim_faults.py/real.yaml 병렬 수정 영향 차단)."""
    ideal_base: dict[str, Any] = {
        "plan_a": False,
        "deadband_rad": 0.0,
        "gravity_sag_rad": 0.0,
        "lag_steps": 0,
        "joint_delay_steps": 0,
        "joint_quantization_rad": 0.0,
        "close_time_s": None,
        "gripper_offset_rad": 0.0,
        "occlusion": "none",
        "bias_start_m": 0.0,
        "loss_dist_m": 0.0,
        "bias_max_m": 0.0,
        "bias_dir": "+x",
        "noise_xy_m": 0.0,
        "noise_yaw_rad": 0.0,
        "delay_steps": 0,
        "dropout_prob": 0.0,
        "smoothing_alpha": 1.0,
        "max_jump_m": None,
        "workspace_xy": None,
    }

    # occlusion_model.yaml real 프로파일 (A4 실측값) 명시 고정
    occ_real_cam: dict[str, Any] = {
        "occlusion": "real",
        "bias_start_m": 0.0339,
        "loss_dist_m": 0.0216,
        "bias_max_m": 0.0101,
        "bias_dir": "+x",
    }

    day1_cam_filters: dict[str, Any] = {
        **occ_real_cam,
        "noise_xy_m": 0.0003,
        "noise_yaw_rad": 0.0,
        "delay_steps": 0,
        "dropout_prob": 0.0,
        "smoothing_alpha": 0.6,
        "max_jump_m": 0.03,
        "workspace_xy": {"x": [0.18, 0.45], "y": [-0.13, 0.13]},
    }

    return {
        "ideal": {**ideal_base, "name": "ideal"},
        "occ_real": {**ideal_base, **occ_real_cam, "name": "occ_real"},
        "bias_10mm": {
            **ideal_base,
            "name": "bias_10mm",
            "occlusion": "none",
            "bias_start_m": 0.0339,
            "loss_dist_m": 0.0,
            "bias_max_m": 0.010,
            "bias_dir": "+x",
        },
        "deadband_0.02": {
            **ideal_base,
            "name": "deadband_0.02",
            "deadband_rad": 0.02,
        },
        "day1_no_servo": {
            **ideal_base,
            **day1_cam_filters,
            "name": "day1_no_servo",
            "deadband_rad": 0.0,
            "close_time_s": 1.2,
        },
        "day1": {
            **ideal_base,
            **day1_cam_filters,
            "name": "day1",
            "deadband_rad": 0.04,
            "close_time_s": 1.2,
        },
    }


FAULT_SPECS = build_fault_specs()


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


def _worker_init() -> None:
    try:
        import torch
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
    except Exception:
        pass


def _run_task(task: dict[str, Any]) -> dict[str, Any]:
    policy = task["policy"]
    fault_name = task["fault_name"]
    config_name = task["config_name"]
    res = run_episode(
        run=policy,
        faults=FAULT_SPECS[fault_name],
        adapter_cfg=CONFIGS[config_name],
        start=(task["x"], task["y"], math.radians(task["yaw_deg"])),
        seed=task["seed"],
        which="best",
    )
    return {
        "policy": policy,
        "fault_name": fault_name,
        "config_name": config_name,
        "cell_id": f"{policy}__{fault_name}__{config_name}",
        "x": round(float(task["x"]), 4),
        "y": round(float(task["y"]), 4),
        "yaw_deg": int(task["yaw_deg"]),
        **res,
    }


def build_tasks(quick: bool) -> list[dict[str, Any]]:
    if quick:
        starts = QUICK_STARTS
        seeds = QUICK_SEEDS
    else:
        starts = [(x, y, yaw) for x in FULL_X for y in FULL_Y for yaw in FULL_YAW_DEG]
        seeds = FULL_SEEDS

    tasks: list[dict[str, Any]] = []
    for pol in POLICIES:
        for fn in FAULT_ORDER:
            for cn in CONFIG_ORDER:
                for sx, sy, syaw in starts:
                    for sd in seeds:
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
    drop_end = sum(1 for r in rows if str(r["end_reason"]) == "dropped")
    drop_any = sum(1 for r in rows if int(r["drops"]) > 0)
    reasons: dict[str, int] = {}
    for r in rows:
        er = str(r["end_reason"])
        reasons[er] = reasons.get(er, 0) + 1
    succ_times = [r["time_to_success_s"] for r in rows if r["time_to_success_s"] is not None]
    return {
        "n": n,
        "success_count": succ,
        "success_rate": succ / n,
        "first_grasp_rate": fg / n,
        "drop_end_count": drop_end,
        "drop_end_rate": drop_end / n,
        "drop_any_rate": drop_any / n,
        "mean_push_mm": float(np.mean([r["cube_push_mm"] for r in rows])),
        "mean_max_stall_s": float(np.mean([r["max_stall_s"] for r in rows])),
        "mean_retry": float(np.mean([r["retry_count"] for r in rows])),
        "mean_visible": float(np.mean([r["visible_fraction"] for r in rows])),
        "mean_time_to_success_s": float(np.mean(succ_times)) if succ_times else None,
        "end_reasons": reasons,
    }


def write_table_md(rows: list[dict[str, Any]], out_md: Path, meta: dict[str, Any]) -> dict[str, Any]:
    by_cell: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_cell[(r["policy"], r["fault_name"], r["config_name"])].append(r)

    stats = {k: summarize_rows(v) for k, v in by_cell.items()}
    xs = sorted({round(float(r["x"]), 4) for r in rows})
    ys = sorted({round(float(r["y"]), 4) for r in rows})
    yaws = sorted({int(r["yaw_deg"]) for r in rows})

    lines: list[str] = [
        "# Policy Comparison: A_sym_v8 vs B_dr_v8",
        "",
        f"- Total episodes: `{len(rows)}` | Quick: `{meta.get('quick', False)}` | Elapsed: `{meta.get('elapsed_s', 0.0):.1f} s`",
        f"- Starts: x={xs}, y={ys}, yaw_deg={yaws}",
        f"- Fixed Config `off`: `trim_ki=0.0, freeze_vision_dist_m=0.0, close_hold_q_rad=None`",
        f"- Fixed Config `on` (Plan A baseline): `trim_ki={BASE_PLAN_A_RUNNER['trim_ki']}, trim_max_rad={BASE_PLAN_A_RUNNER['trim_max_rad']}, "
        f"trim_deadzone_rad={BASE_PLAN_A_RUNNER['trim_deadzone_rad']}, freeze_vision_dist_m={BASE_PLAN_A_RUNNER['freeze_vision_dist_m']}, "
        f"freeze_vision_max_z_m={BASE_PLAN_A_RUNNER['freeze_vision_max_z_m']}, close_hold_q_rad={BASE_PLAN_A_RUNNER['close_hold_q_rad']}`",
        "- Fixed Occlusion (`occ_real`, `day1_no_servo`, `day1`): `bias_start_m=0.0339, loss_dist_m=0.0216, bias_max_m=0.0101, bias_dir=+x`",
        "",
        "## 1. Head-to-Head Comparison (B_dr_v8 vs A_sym_v8)",
        "",
        "| Fault | Config | N | A_sym_v8 Success | B_dr_v8 Success | Δ Success (%p) | A Drop (%) | B Drop (%) | A Push (mm) | B Push (mm) | A Max Stall (s) | B Max Stall (s) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    deltas: dict[str, dict[str, Any]] = {}
    for fn in FAULT_ORDER:
        for cn in CONFIG_ORDER:
            sa = stats.get(("A_sym_v8", fn, cn))
            sb = stats.get(("B_dr_v8", fn, cn))
            if not sa or not sb or sa["n"] == 0 or sb["n"] == 0:
                lines.append(f"| {fn} | {cn} | 0 | - | - | - | - | - | - | - | - | - |")
                continue
            d_succ = (sb["success_rate"] - sa["success_rate"]) * 100.0
            key = f"{fn}__{cn}"
            deltas[key] = {
                "a_success": round(sa["success_rate"], 4),
                "b_success": round(sb["success_rate"], 4),
                "delta_success_pp": round(d_succ, 1),
                "a_drop": round(sa["drop_end_rate"], 4),
                "b_drop": round(sb["drop_end_rate"], 4),
                "a_push_mm": round(sa["mean_push_mm"], 2),
                "b_push_mm": round(sb["mean_push_mm"], 2),
                "a_max_stall_s": round(sa["mean_max_stall_s"], 2),
                "b_max_stall_s": round(sb["mean_max_stall_s"], 2),
            }
            lines.append(
                f"| {fn} | {cn} | {sa['n']} "
                f"| {sa['success_rate']*100:.1f}% ({sa['success_count']}/{sa['n']}) "
                f"| {sb['success_rate']*100:.1f}% ({sb['success_count']}/{sb['n']}) "
                f"| {d_succ:+.1f} "
                f"| {sa['drop_end_rate']*100:.1f}% "
                f"| {sb['drop_end_rate']*100:.1f}% "
                f"| {sa['mean_push_mm']:.2f} "
                f"| {sb['mean_push_mm']:.2f} "
                f"| {sa['mean_max_stall_s']:.2f} "
                f"| {sb['mean_max_stall_s']:.2f} |"
            )

    lines.extend([
        "",
        "## 2. Full Cell Breakdown (Policy × Fault × Config)",
        "",
        "| Policy | Fault | Config | N | Success | 1st Grasp | Drop (end) | Drop (any) | Push (mm) | Max Stall (s) | Retry | Visible | Time-to-Succ (s) | End Reasons |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ])
    for fn in FAULT_ORDER:
        for cn in CONFIG_ORDER:
            for pol in POLICIES:
                s = stats.get((pol, fn, cn))
                if not s or s["n"] == 0:
                    lines.append(f"| {pol} | {fn} | {cn} | 0 | - | - | - | - | - | - | - | - | - | - |")
                    continue
                tts = f"{s['mean_time_to_success_s']:.2f}" if s["mean_time_to_success_s"] is not None else "-"
                lines.append(
                    f"| {pol} | {fn} | {cn} "
                    f"| {s['n']} "
                    f"| {s['success_rate']*100:.1f}% ({s['success_count']}/{s['n']}) "
                    f"| {s['first_grasp_rate']*100:.1f}% "
                    f"| {s['drop_end_rate']*100:.1f}% "
                    f"| {s['drop_any_rate']*100:.1f}% "
                    f"| {s['mean_push_mm']:.2f} "
                    f"| {s['mean_max_stall_s']:.2f} "
                    f"| {s['mean_retry']:.2f} "
                    f"| {s['mean_visible']*100:.1f}% "
                    f"| {tts} "
                    f"| `{s['end_reasons']}` |"
                )

    lines.extend([
        "",
        "## 3. Marginal Success Rate by Start Coordinate (x, y, yaw_deg)",
        "",
        "| Axis | Value | ideal+off (A/B) | occ_real+off (A/B) | occ_real+on (A/B) | day1_no_servo+off (A/B) | day1+on (A/B) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    focus_pairs = [
        ("ideal", "off"),
        ("occ_real", "off"),
        ("occ_real", "on"),
        ("day1_no_servo", "off"),
        ("day1", "on"),
    ]
    for axis, vals in [("x", xs), ("y", ys), ("yaw_deg", yaws)]:
        for v in vals:
            cols = []
            for fn, cn in focus_pairs:
                sub_a = [r for r in by_cell.get(("A_sym_v8", fn, cn), []) if r[axis] == v]
                sub_b = [r for r in by_cell.get(("B_dr_v8", fn, cn), []) if r[axis] == v]
                if sub_a and sub_b:
                    ra = sum(1 for r in sub_a if r["success"]) / len(sub_a) * 100.0
                    rb = sum(1 for r in sub_b if r["success"]) / len(sub_b) * 100.0
                    cols.append(f"{ra:.1f}% / {rb:.1f}%")
                else:
                    cols.append("-")
            lines.append(f"| {axis} | {v} | " + " | ".join(cols) + " |")

    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")

    return {"stats": stats, "deltas": deltas}


def generate_compare_plot(rows: list[dict[str, Any]], out_dir: Path) -> Path:
    by_cell: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_cell[(r["policy"], r["fault_name"], r["config_name"])].append(r)
    stats = {k: summarize_rows(v) for k, v in by_cell.items()}

    x = np.arange(len(FAULT_ORDER))
    w = 0.20

    fig, axes = plt.subplots(2, 2, figsize=(15.0, 9.5))

    def _vals(pol: str, cn: str, metric: str, scale: float = 1.0) -> list[float]:
        out = []
        for fn in FAULT_ORDER:
            s = stats.get((pol, fn, cn))
            if not s or s["n"] == 0:
                out.append(0.0)
            else:
                out.append(float(s[metric]) * scale)
        return out

    series = [
        ("A_sym_v8", "off", "A_sym_v8 + off", "#1f77b4", -1.5 * w),
        ("B_dr_v8", "off", "B_dr_v8 + off", "#ff7f0e", -0.5 * w),
        ("A_sym_v8", "on", "A_sym_v8 + on", "#2ca02c", +0.5 * w),
        ("B_dr_v8", "on", "B_dr_v8 + on", "#d62728", +1.5 * w),
    ]

    panels = [
        (axes[0, 0], "success_rate", 100.0, "Success Rate (%)", (0, 112), ".0f"),
        (axes[0, 1], "drop_end_rate", 100.0, "Drop Rate (end_reason=='dropped', %)", (0, 100), ".0f"),
        (axes[1, 0], "mean_push_mm", 1.0, "Mean Cube Push Before Grasp (mm)", None, ".1f"),
        (axes[1, 1], "mean_max_stall_s", 1.0, "Mean Max Stall (s)", None, ".1f"),
    ]

    for ax, metric, scale, title, ylim, fmt in panels:
        for pol, cn, label, color, offset in series:
            vals = _vals(pol, cn, metric, scale)
            bars = ax.bar(x + offset, vals, width=w, label=label, color=color, alpha=0.9)
            for b, v in zip(bars, vals):
                ax.text(
                    b.get_x() + b.get_width() / 2.0,
                    v + (1.5 if scale == 100.0 else 0.3),
                    f"{v:{fmt}}",
                    ha="center",
                    va="bottom",
                    fontsize=7,
                    rotation=90 if scale == 100.0 else 0,
                )
        ax.set_xticks(x)
        ax.set_xticklabels(FAULT_ORDER, fontsize=9, rotation=15)
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        if ylim is not None:
            ax.set_ylim(*ylim)

    axes[0, 0].legend(loc="upper right", fontsize=8.5, ncol=2)
    fig.suptitle("Policy Fault Tolerance Comparison: A_sym_v8 vs B_dr_v8", fontsize=13, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.96])

    out_png = out_dir / "compare_bar.png"
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png, dpi=150)
    plt.close(fig)
    return out_png


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="빠른 검증 모드: start (0.300,0,0), seed 2")
    ap.add_argument("--resume", action="store_true", help="기존 results.jsonl 이어서 실행")
    ap.add_argument("--workers", type=int, default=8, help="병렬 워커 수 (기본 8)")
    ap.add_argument("--report-only", action="store_true", help="기존 results.jsonl 로 표·그림만 재생성")
    ap.add_argument("--out", default=str(OUT_DIR))
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / "results.jsonl"

    t0 = time.perf_counter()
    existing_rows = load_jsonl(jsonl_path) if (args.resume or args.report_only) else []
    done_keys = {_task_key(r) for r in existing_rows}

    if args.report_only:
        all_rows = existing_rows
    else:
        tasks = build_tasks(quick=args.quick)
        if args.resume:
            pending = [t for t in tasks if _task_key(t) not in done_keys]
            mode = "a"
        else:
            pending = tasks
            mode = "w"
            existing_rows = []
            done_keys.clear()

        print(
            f"[compare_policies_faults] total_tasks={len(tasks)}, pending={len(pending)}, "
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
                        if idx % 12 == 0 or idx == len(pending):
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
                            if idx % 24 == 0 or idx == len(pending):
                                print(f"  progress: {idx}/{len(pending)} ({time.perf_counter()-t0:.1f}s)", flush=True)

        all_rows = existing_rows + new_rows

    elapsed = time.perf_counter() - t0
    write_table_md(
        all_rows,
        out_dir / "table.md",
        {"quick": args.quick, "elapsed_s": elapsed},
    )
    out_png = generate_compare_plot(all_rows, out_dir)
    print(f"[compare_policies_faults] done {len(all_rows)} rows in {elapsed:.1f}s -> {out_dir}", flush=True)
    print(f"[compare_policies_faults] plot: {out_png.name}", flush=True)


if __name__ == "__main__":
    main()
