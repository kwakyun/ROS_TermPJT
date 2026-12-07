"""1일차 실물 실패 재현 및 V1~V3 검증 러너.

실행:
  python -m tools.repro_day1           # V1(10시드) + V2 + ideal/day1/day1_planA 각 5시드 + V3(필요 시 스윕)
  python -m tools.repro_day1 --quick   # 빠른 동작 확인(각 2시드)
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from pickplace.env import DEFAULT_MODEL, ROOT
from pickplace.kinematics import GRIPPER_INDEX, JOINT_NAMES, ArmKinematics
from tools.sim_faults import PRESETS, check_parity, load_occlusion_params, run_episode

START_DAY1 = (0.303, 0.0, 0.05)
OUT_DIR = ROOT / "reports" / "repro_day1"
REAL_LOG_1 = ROOT / "logs" / "real" / "20261130_214814_trial1.csv"
REAL_LOG_2 = ROOT / "logs" / "real" / "20261130_215457_trial2.csv"


def _load_real_trace(path: Path) -> dict[str, np.ndarray]:
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    kin = ArmKinematics(DEFAULT_MODEL)
    ts = np.array([float(r["t"]) for r in rows])
    qs = np.array([[float(r[f"q_{n}"]) for n in JOINT_NAMES] for r in rows])
    tgs = np.array([[float(r[f"tgt_{n}"]) for n in JOINT_NAMES] for r in rows])
    vis = np.array([int(r["cube_visible"]) for r in rows])
    est_x = np.array([float(r["est_x"]) for r in rows])
    ag = np.array([float(r["a_grip"]) for r in rows])
    gps = np.array([kin.fk(q)["grasp_point"] for q in qs])
    return {
        "t": ts, "q": qs, "tgt": tgs, "vis": vis,
        "est_x": est_x, "a_grip": ag, "gp": gps,
        "q_grip": qs[:, GRIPPER_INDEX],
        "elbow_err": np.abs(tgs[:, 2] - qs[:, 2]),
    }


def _summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    succ = sum(1 for r in rows if r["success"])
    fg = sum(1 for r in rows if r["first_grasp_success"])
    fc_times = [r["first_close_t"] for r in rows if r["first_close_t"] is not None]
    succ_times = [r["time_to_success_s"] for r in rows if r["time_to_success_s"] is not None]
    reasons: dict[str, int] = {}
    for r in rows:
        reasons[r["end_reason"]] = reasons.get(r["end_reason"], 0) + 1
    return {
        "n": n,
        "success_count": succ,
        "success_rate": round(succ / max(n, 1), 3),
        "first_grasp_count": fg,
        "first_grasp_rate": round(fg / max(n, 1), 3),
        "mean_first_close_t": round(float(np.mean(fc_times)), 2) if fc_times else None,
        "mean_n_close_attempts": round(float(np.mean([r["n_close_attempts"] for r in rows])), 2),
        "mean_cube_push_mm": round(float(np.mean([r["cube_push_mm"] for r in rows])), 2),
        "mean_stall_time_s": round(float(np.mean([r["stall_time_s"] for r in rows])), 2),
        "mean_max_stall_s": round(float(np.mean([r["max_stall_s"] for r in rows])), 2),
        "max_stall_s_worst": round(float(np.max([r["max_stall_s"] for r in rows])), 2),
        "mean_retry_count": round(float(np.mean([r["retry_count"] for r in rows])), 2),
        "mean_visible_fraction": round(float(np.mean([r["visible_fraction"] for r in rows])), 3),
        "mean_time_to_success_s": round(float(np.mean(succ_times)), 2) if succ_times else None,
        "end_reasons": reasons,
    }


def evaluate_v3(day1_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """V3 4개 조건 판정: (a) 소실 후 닫힘 (b) 빈 닫힘 (c) max_stall_s >= 5s (d) retry_count == 0."""
    n = len(day1_rows)
    cond_a = sum(1 for r in day1_rows if r.get("first_close_lost_vision") is True)
    cond_b = sum(1 for r in day1_rows if r.get("first_close_empty") is True)
    cond_c = sum(1 for r in day1_rows if r["max_stall_s"] >= 5.0)
    cond_d = sum(1 for r in day1_rows if r["retry_count"] == 0)
    reproduced_flags = {
        "a_lost_vision_before_close": cond_a >= max(1, (n + 1) // 2),
        "b_empty_close": cond_b >= max(1, (n + 1) // 2),
        "c_stall_ge_5s": cond_c >= max(1, (n + 1) // 2),
        "d_zero_retry": cond_d >= max(1, (n + 1) // 2),
    }
    return {
        "counts": {
            "a_lost_vision_before_close": f"{cond_a}/{n}",
            "b_empty_close": f"{cond_b}/{n}",
            "c_stall_ge_5s": f"{cond_c}/{n}",
            "d_zero_retry": f"{cond_d}/{n}",
        },
        "flags": reproduced_flags,
        "reproduced_count": sum(1 for v in reproduced_flags.values() if v),
    }


def run_v3_sweep() -> list[dict[str, Any]]:
    """V3 일부 조건 미재현 시 deadband / close_time / bias_max 작은 스윕 수행."""
    sweep_rows = []
    db_candidates: list[tuple[str, Any]] = [
        ("0.015", 0.015),
        ("0.020", 0.020),
        ("0.040", 0.040),
        ("joint[0.005,0.005,0.04,0.015,0.04,0.005]", [0.005, 0.005, 0.04, 0.015, 0.04, 0.005]),
    ]
    for db_label, db in db_candidates:
        for ct in (1.2, 1.5):
            for bmax in (0.010, 0.018, 0.025):
                f = dict(PRESETS["day1"])
                f["deadband_rad"] = db
                f["close_time_s"] = ct
                f["bias_max_m"] = bmax
                res = run_episode(run="A_sym_v8", faults=f, start=START_DAY1, seed=0)
                v3 = evaluate_v3([res])
                sweep_rows.append({
                    "deadband_label": db_label,
                    "deadband_rad": db,
                    "close_time_s": ct,
                    "bias_max_m": bmax,
                    "reproduced_count": v3["reproduced_count"],
                    "flags": v3["flags"],
                    "first_close_lost_vision": res["first_close_lost_vision"],
                    "first_close_empty": res["first_close_empty"],
                    "max_stall_s": res["max_stall_s"],
                    "retry_count": res["retry_count"],
                    "cube_push_mm": res["cube_push_mm"],
                    "first_close_t": res["first_close_t"],
                    "end_reason": res["end_reason"],
                })
    return sweep_rows


def plot_timeline(sim_day1_csv: Path, sim_planA_csv: Path, out_png: Path) -> None:
    r1 = _load_real_trace(REAL_LOG_1)
    r2 = _load_real_trace(REAL_LOG_2)
    s1 = _load_real_trace(sim_day1_csv)
    sA = _load_real_trace(sim_planA_csv)

    fig, axes = plt.subplots(4, 1, figsize=(11, 10), sharex=True)

    # 1) est_x (mm) & visible markers
    ax = axes[0]
    ax.plot(r1["t"], r1["est_x"] * 1000.0, label="Real trial1", color="#d62728", lw=1.6)
    ax.plot(r2["t"], r2["est_x"] * 1000.0, label="Real trial2", color="#ff7f0e", lw=1.3, alpha=0.85)
    ax.plot(s1["t"], s1["est_x"] * 1000.0, label="Sim day1 (seed0)", color="#1f77b4", lw=1.8, ls="--")
    ax.plot(sA["t"], sA["est_x"] * 1000.0, label="Sim day1_planA (seed0)", color="#2ca02c", lw=1.4, ls=":")
    ax.axhline(303.0, color="gray", lw=0.8, ls=":", label="Start x (303 mm)")
    ax.set_ylabel("est_x [mm]")
    ax.set_title("Day 1 Real Failures vs Simulation Fault Harness (start = 0.303, 0.000, 0.05 rad)")
    ax.legend(loc="upper left", ncol=3, fontsize=8)
    ax.grid(alpha=0.25)

    # 2) cube_visible (0/1)
    ax = axes[1]
    ax.step(r1["t"], r1["vis"] + 0.04, where="post", label="Real trial1 vis", color="#d62728", lw=1.3)
    ax.step(r2["t"], r2["vis"] + 0.02, where="post", label="Real trial2 vis", color="#ff7f0e", lw=1.1, alpha=0.85)
    ax.step(s1["t"], s1["vis"] - 0.02, where="post", label="Sim day1 vis", color="#1f77b4", lw=1.5, ls="--")
    ax.step(sA["t"], sA["vis"] - 0.04, where="post", label="Sim planA vis", color="#2ca02c", lw=1.2, ls=":")
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["Lost (0)", "Vis (1)"])
    ax.set_ylabel("Visibility")
    ax.grid(alpha=0.25)

    # 3) gripper joint (policy rad)
    ax = axes[2]
    ax.plot(r1["t"], r1["q_grip"], color="#d62728", lw=1.6, label="Real trial1 q_grip")
    ax.plot(r2["t"], r2["q_grip"], color="#ff7f0e", lw=1.3, alpha=0.85, label="Real trial2 q_grip")
    ax.plot(s1["t"], s1["q_grip"], color="#1f77b4", lw=1.8, ls="--", label="Sim day1 q_grip")
    ax.plot(sA["t"], sA["q_grip"], color="#2ca02c", lw=1.4, ls=":", label="Sim planA q_grip")
    ax.axhline(-0.05, color="k", lw=0.9, ls="--", label="grasp_detect (-0.05)")
    ax.set_ylabel("q_gripper [rad]")
    ax.legend(loc="upper right", ncol=3, fontsize=8)
    ax.grid(alpha=0.25)

    # 4) elbow_flex command-measure error |tgt - q|
    ax = axes[3]
    ax.plot(r1["t"], r1["elbow_err"], color="#d62728", lw=1.6, label="Real trial1 |tgt-q| elbow")
    ax.plot(r2["t"], r2["elbow_err"], color="#ff7f0e", lw=1.3, alpha=0.85, label="Real trial2 |tgt-q| elbow")
    ax.plot(s1["t"], s1["elbow_err"], color="#1f77b4", lw=1.8, ls="--", label="Sim day1 |tgt-q| elbow")
    ax.plot(sA["t"], sA["elbow_err"], color="#2ca02c", lw=1.4, ls=":", label="Sim planA |tgt-q| elbow")
    ax.axhline(0.04, color="purple", lw=0.9, ls=":", label="deadband (0.04 rad)")
    ax.set_ylabel("|tgt-q| elbow [rad]")
    ax.set_xlabel("Time t [s]")
    ax.legend(loc="upper right", ncol=3, fontsize=8)
    ax.grid(alpha=0.25)

    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png, dpi=150)
    plt.close(fig)


def write_markdown_table(out_md: Path, v1_summary: dict, parity: dict,
                         preset_summaries: dict[str, dict],
                         preset_rows: dict[str, list[dict]],
                         v3_eval: dict, sweep_rows: list[dict],
                         occ_params: dict) -> None:
    lines = [
        "# Day 1 Reproduction & Fault Harness Validation",
        "",
        f"- Start pose: `{START_DAY1}` | Policy: `A_sym_v8`",
        f"- Occlusion params (`recommended`): `{occ_params}`",
        "",
        "## V1 & V2 Verification",
        f"- **V1 (ideal 10 seeds)**: {v1_summary['success_count']}/{v1_summary['n']} success "
        f"(pass criterion: >= 8/10, mean time {v1_summary['mean_time_to_success_s']} s)",
        f"- **V2 (obs & step_q parity)**: `max_obs_diff={parity['max_obs_diff']:.2e}`, "
        f"`max_q_diff={parity['max_q_diff']:.2e}`, "
        f"`max_stepq_obs_diff={parity['max_stepq_obs_diff']:.2e}`, "
        f"`max_stepq_joint_diff={parity['max_stepq_joint_diff']:.2e}`",
        "",
        "## Preset Comparison (5 seeds each at start (0.303, 0, 0.05))",
        "",
        "| Preset | Success | 1st Grasp | 1st Close (s) | Push (mm) | Stall (s) | Max Stall (s) | Retries | Visible | End Reasons |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for name in ("ideal", "day1", "day1_planA"):
        s = preset_summaries[name]
        lines.append(
            f"| {name} | {s['success_count']}/{s['n']} ({s['success_rate']*100:.0f}%) "
            f"| {s['first_grasp_count']}/{s['n']} "
            f"| {s['mean_first_close_t']} "
            f"| {s['mean_cube_push_mm']:.2f} "
            f"| {s['mean_stall_time_s']:.2f} "
            f"| {s['mean_max_stall_s']:.2f} "
            f"| {s['mean_retry_count']:.2f} "
            f"| {s['mean_visible_fraction']*100:.1f}% "
            f"| `{s['end_reasons']}` |"
        )

    lines.extend([
        "",
        "## V3 Day 1 Reproduction Check",
        f"- Reproduced: **{v3_eval['reproduced_count']}/4**",
        f"- (a) Lost vision before close: `{v3_eval['counts']['a_lost_vision_before_close']}` -> {v3_eval['flags']['a_lost_vision_before_close']}",
        f"- (b) Empty close on 1st attempt: `{v3_eval['counts']['b_empty_close']}` -> {v3_eval['flags']['b_empty_close']}",
        f"- (c) Max stall >= 5.0 s: `{v3_eval['counts']['c_stall_ge_5s']}` -> {v3_eval['flags']['c_stall_ge_5s']}",
        f"- (d) Zero retries: `{v3_eval['counts']['d_zero_retry']}` -> {v3_eval['flags']['d_zero_retry']}",
        "",
        "## Per-Seed Breakdown",
        "",
        "| Preset | Seed | Success | End Reason | 1st Close (s) | Lost Vis @ Close | Empty Close | Push (mm) | Max Stall (s) | Retries | Vis % |",
        "|---|---:|---|---|---:|---|---|---:|---:|---:|---:|",
    ])
    for name in ("ideal", "day1", "day1_planA"):
        for r in preset_rows[name]:
            lines.append(
                f"| {name} | {r['seed']} | {r['success']} | {r['end_reason']} | {r['first_close_t']} "
                f"| {r['first_close_lost_vision']} | {r['first_close_empty']} | {r['cube_push_mm']:.2f} "
                f"| {r['max_stall_s']:.2f} | {r['retry_count']} | {r['visible_fraction']*100:.1f}% |"
            )

    if sweep_rows:
        lines.extend([
            "",
            "## V3 Parameter Sweep (triggered because V3 < 4/4 on default day1)",
            "",
            "| deadband_rad | close_time_s | bias_max_m | Reproduced | 1st Close (s) | Lost Vis | Empty Close | Max Stall (s) | Retries | Push (mm) | End Reason |",
            "|---|---:|---:|---:|---:|---|---|---:|---:|---:|---|",
        ])
        for sw in sweep_rows:
            lines.append(
                f"| `{sw['deadband_label']}` | {sw['close_time_s']:.2f} | {sw['bias_max_m']:.3f} "
                f"| {sw['reproduced_count']}/4 | {sw['first_close_t']} | {sw['first_close_lost_vision']} | {sw['first_close_empty']} "
                f"| {sw['max_stall_s']:.2f} | {sw['retry_count']} | {sw['cube_push_mm']:.2f} | {sw['end_reason']} |"
            )

    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="빠른 검증 모드 (V1 3시드, 프리셋 2시드)")
    ap.add_argument("--run", default="A_sym_v8")
    ap.add_argument("--out", default=str(OUT_DIR), help="출력 디렉터리 (기본 reports/repro_day1)")
    args = ap.parse_args()

    out_dir = Path(args.out)
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    n_v1 = 3 if args.quick else 10
    n_preset = 2 if args.quick else 5

    print(f"[repro_day1] V2 parity check (run={args.run})...")
    parity = check_parity(run=args.run, seed=3, steps=200)
    print("  V2:", parity)

    print(f"[repro_day1] V1 ideal ({n_v1} seeds)...")
    v1_rows = [
        run_episode(run=args.run, faults=PRESETS["ideal"], start=START_DAY1, seed=s)
        for s in range(n_v1)
    ]
    v1_summary = _summarize_rows(v1_rows)
    print(f"  V1: {v1_summary['success_count']}/{v1_summary['n']}")

    preset_rows: dict[str, list[dict[str, Any]]] = {}
    preset_summaries: dict[str, dict[str, Any]] = {}
    day1_csv = out_dir / "day1_trace_seed0.csv"
    planA_csv = out_dir / "day1_planA_trace_seed0.csv"

    for name in ("ideal", "day1", "day1_planA"):
        print(f"[repro_day1] Running preset '{name}' ({n_preset} seeds)...")
        rows = []
        for s in range(n_preset):
            tpath = None
            if s == 0 and name == "day1":
                tpath = day1_csv
            elif s == 0 and name == "day1_planA":
                tpath = planA_csv
            rows.append(run_episode(run=args.run, faults=PRESETS[name], start=START_DAY1, seed=s, trace_path=tpath))
        preset_rows[name] = rows
        preset_summaries[name] = _summarize_rows(rows)
        print(f"  {name}: {preset_summaries[name]}")

    v3_eval = evaluate_v3(preset_rows["day1"])
    print("  V3:", v3_eval)

    sweep_rows: list[dict[str, Any]] = []
    if v3_eval["reproduced_count"] < 4 and not args.quick:
        print("[repro_day1] V3 < 4/4 -> running small parameter sweep...")
        sweep_rows = run_v3_sweep()

    occ_params = load_occlusion_params("recommended")
    plot_timeline(day1_csv, planA_csv, out_dir / "timeline_day1_vs_real.png")
    write_markdown_table(
        out_dir / "table.md", v1_summary, parity,
        preset_summaries, preset_rows, v3_eval, sweep_rows, occ_params,
    )
    (out_dir / "results.json").write_text(
        json.dumps({
            "v1_summary": v1_summary,
            "v1_rows": v1_rows,
            "v2_parity": parity,
            "preset_summaries": preset_summaries,
            "preset_rows": preset_rows,
            "v3_eval": v3_eval,
            "sweep_rows": sweep_rows,
            "occ_params": occ_params,
        }, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"[repro_day1] Done. Outputs written to {out_dir}")


if __name__ == "__main__":
    main()
