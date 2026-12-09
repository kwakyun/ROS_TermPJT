"""Benchmark horizontal grasp roll offsets (0, +90 deg, -90 deg) and top-view occlusion.

Evaluates A_sym_v8 (without retraining) using current real/config/real.yaml runner settings
(smoothing, approach guard hysteresis/slew, per-joint trim cap, grasp_obs_remap, recovery)
across:
  - Suite A: Ideal official 10 seeds (0..9) + 27-point boundary grid + raw 0-deg baseline
  - Suite B: joint_db_day2 (realistic per-joint deadbands) + day1_planA (0.04 rad all joints)
  - Top-view rendered occlusion comparison (MUJOCO_GL=glfw) at z in [0.08, 0.055, 0.035, 0.020]

Usage:
  MUJOCO_GL=glfw python -m tools.eval_horizontal_grasp --workers 6
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
import concurrent.futures
import csv
import math
import multiprocessing
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
import yaml

from pickplace.controller import ready_pose
from pickplace.env import DEFAULT_MODEL, PickPlaceEnv, ROOT
from pickplace.kinematics import GRIPPER_INDEX, JOINT_NAMES, ROLL_INDEX, ArmKinematics
from tools.occlusion_replay import SIM_HSV_RANGES, build_sim_calibration, px_per_m2_at_top
from tools.sim_faults import PRESETS, load_real_config, load_run_bundle, run_episode

REAL_DIR = ROOT / "real"
if str(REAL_DIR) not in sys.path:
    sys.path.insert(0, str(REAL_DIR))
from vision import color_mask, detect_cube_hsv, load_homography  # noqa: E402


ANGLES: list[tuple[str, float]] = [
    ("0deg", 0.0),
    ("+90deg", 1.5708),
    ("-90deg", -1.5708),
]

OFFICIAL_SEEDS = list(range(10))
BOUNDARY_X = [0.270, 0.300, 0.330]
BOUNDARY_Y = [-0.060, 0.000, 0.060]
BOUNDARY_YAW = [0.0, 0.39, 0.785]

JOINT_ROLL_LIMITS = (-2.74385, 2.84121)
ACCEPTANCE_ROLL_BAND = (-2.60, 2.70)
DQ_SIGN_EPS_RAD = 5e-4

RAW_IDEAL_ADAPTER_OFF: dict[str, Any] = {
    "grasp_roll_offset_rad": 0.0,
    "trim_ki": 0.0,
    "freeze_vision_dist_m": 0.0,
    "close_hold_q_rad": None,
    "grip_open_boost_rad": 0.0,
    "gripper_open_boost_rad": 0.0,
    "approach_guard_z_m": 0.0,
    "target_smooth_alpha": 1.0,
    "max_arm_target_delta_rad": 0.0,
    "grasp_obs_remap_enabled": False,
    "grasp_obs_recenter_enabled": False,
    "grasp_roll_window_rad": 0.0,
    "recovery_enabled": False,
}


def build_fault_suites() -> dict[str, dict[str, Any]]:
    """Build fault parameter dicts for Suite A and Suite B."""
    ideal_plan_a = dict(PRESETS["ideal"])
    ideal_plan_a["plan_a"] = True

    joint_db_day2 = {
        **PRESETS["ideal"],
        "name": "joint_db_day2",
        "plan_a": True,
        "deadband_rad": [0.015, 0.030, 0.040, 0.015, 0.015, 0.0],
        "close_time_s": 1.2,
        "occlusion": "recommended",
        "bias_max_m": None,
        "noise_xy_m": 0.0003,
        "smoothing_alpha": 0.6,
        "max_jump_m": 0.03,
        "workspace_xy": {"x": [0.18, 0.45], "y": [-0.13, 0.13]},
    }

    day1_plan_a = dict(PRESETS["day1_planA"])
    day1_plan_a["bias_max_m"] = None

    return {
        "ideal_raw": dict(PRESETS["ideal"]),
        "ideal_realcfg": ideal_plan_a,
        "joint_db_day2": joint_db_day2,
        "day1_planA": day1_plan_a,
    }


def _count_sign_reversals(dq_col: np.ndarray, eps: float = DQ_SIGN_EPS_RAD) -> int:
    nz = dq_col[np.abs(dq_col) > eps]
    if len(nz) < 2:
        return 0
    signs = np.sign(nz)
    return int(np.sum(signs[1:] != signs[:-1]))


def _extract_trace_metrics(
    trace_path: Path,
    kin: ArmKinematics,
    start_xy: np.ndarray,
) -> dict[str, Any]:
    """Extract centering error, roll range, smoothness, and IK error from a trace CSV."""
    with trace_path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return {
            "pre_close_err_mm": None,
            "pre_close_est_err_mm": None,
            "max_abs_q_roll": None,
            "min_q_roll": None,
            "max_q_roll": None,
            "roll_margin_min": None,
            "within_roll_260_270": False,
            "max_dtgt_arm_rad": None,
            "max_dtgt_arm_approach_rad": None,
            "dq_sign_rev": 0,
            "ik_error_max_mm": None,
            "approach_steps": 0,
            "total_steps": 0,
        }

    q_all = np.array([[float(r[f"q_{n}"]) for n in JOINT_NAMES] for r in rows], dtype=float)
    tgt_arm = np.array([[float(r[f"tgt_{n}"]) for n in JOINT_NAMES[:5]] for r in rows], dtype=float)
    a_grip = np.array([float(r["a_grip"]) for r in rows], dtype=float)
    ik_errs = np.array([float(r["ik_error"]) for r in rows], dtype=float)

    close_idxs = np.where(a_grip > 0.0)[0]
    if len(close_idxs) > 0:
        fc_idx = int(close_idxs[0])
        gp_fc = kin.fk(q_all[fc_idx])["grasp_point"][:2]
        pre_close_err_mm = float(np.linalg.norm(gp_fc - start_xy) * 1000.0)
        est_fc = np.array([float(rows[fc_idx]["est_x"]), float(rows[fc_idx]["est_y"])], dtype=float)
        pre_close_est_err_mm = float(np.linalg.norm(gp_fc - est_fc) * 1000.0)
        app_end = fc_idx + 1
    else:
        pre_close_err_mm = None
        pre_close_est_err_mm = None
        app_end = len(rows)

    q_roll = q_all[:, ROLL_INDEX]
    min_roll = float(np.min(q_roll))
    max_roll = float(np.max(q_roll))
    max_abs_roll = float(np.max(np.abs(q_roll)))
    roll_margin = float(min(min_roll - JOINT_ROLL_LIMITS[0], JOINT_ROLL_LIMITS[1] - max_roll))
    within_band = bool(min_roll >= ACCEPTANCE_ROLL_BAND[0] and max_roll <= ACCEPTANCE_ROLL_BAND[1])

    if len(tgt_arm) >= 2:
        dtgt = np.abs(np.diff(tgt_arm, axis=0))
        max_dtgt = float(np.max(dtgt))
        max_dtgt_app = float(np.max(dtgt[: max(1, app_end - 1)])) if app_end >= 2 else 0.0
    else:
        max_dtgt = 0.0
        max_dtgt_app = 0.0

    q_app_arm = q_all[:app_end, :5]
    dq_rev = 0
    if len(q_app_arm) >= 3:
        dq_app = np.diff(q_app_arm, axis=0)
        for j in range(5):
            dq_rev += _count_sign_reversals(dq_app[:, j])

    return {
        "pre_close_err_mm": round(pre_close_err_mm, 3) if pre_close_err_mm is not None else None,
        "pre_close_est_err_mm": round(pre_close_est_err_mm, 3) if pre_close_est_err_mm is not None else None,
        "max_abs_q_roll": round(max_abs_roll, 4),
        "min_q_roll": round(min_roll, 4),
        "max_q_roll": round(max_roll, 4),
        "roll_margin_min": round(roll_margin, 4),
        "within_roll_260_270": within_band,
        "max_dtgt_arm_rad": round(max_dtgt, 4),
        "max_dtgt_arm_approach_rad": round(max_dtgt_app, 4),
        "dq_sign_rev": int(dq_rev),
        "ik_error_max_mm": round(float(np.max(ik_errs)), 2),
        "approach_steps": int(app_end),
        "total_steps": int(len(rows)),
    }


_WORKER_KIN: ArmKinematics | None = None
_WORKER_CFG: dict | None = None


def _init_worker(run: str) -> None:
    global _WORKER_KIN, _WORKER_CFG
    cfg, _ = load_run_bundle(run, which="best")
    c = cfg["control"]
    _WORKER_CFG = cfg
    _WORKER_KIN = ArmKinematics(
        DEFAULT_MODEL,
        iterations=c["ik_iterations"],
        damping=c["ik_damping"],
        orientation_weight=c["ik_orientation_weight"],
    )


def _run_task(task: dict[str, Any]) -> dict[str, Any]:
    global _WORKER_KIN
    if _WORKER_KIN is None:
        _init_worker(task["run"])
    assert _WORKER_KIN is not None

    with tempfile.TemporaryDirectory() as tmpdir:
        tp = Path(tmpdir) / "trace.csv"
        res = run_episode(
            run=task["run"],
            faults=task["faults"],
            adapter_cfg=task["adapter_cfg"],
            start=task["start"],
            seed=task["seed"],
            trace_path=tp,
            which=task["which"],
            use_recovery=task["use_recovery"],
            extended_trace=True,
        )
        tmet = _extract_trace_metrics(tp, _WORKER_KIN, np.asarray(res["start_xy"], dtype=float))

    grasped = bool(int(res["max_stage"]) >= 1)
    return {
        "suite": task["suite"],
        "condition": task["condition"],
        "angle_label": task["angle_label"],
        "roll_offset_rad": task["roll_offset_rad"],
        "seed": task["seed"],
        "start_x": task["start"][0] if task["start"] is not None else res["start_xy"][0],
        "start_y": task["start"][1] if task["start"] is not None else res["start_xy"][1],
        "start_yaw": task["start"][2] if task["start"] is not None else "",
        "success": bool(res["success"]),
        "first_grasp_success": bool(res["first_grasp_success"]),
        "grasped": grasped,
        "max_stage": int(res["max_stage"]),
        "drops": int(res["drops"]),
        "n_close_attempts": int(res["n_close_attempts"]),
        "recovery_count": int(res["recovery_count"]),
        "recovery_triggers": ";".join(res.get("recovery_triggers", [])),
        "end_reason": str(res["end_reason"]),
        "sim_time_s": res["sim_time_s"],
        "time_to_success_s": res["time_to_success_s"],
        "cube_push_mm": res["cube_push_mm"],
        "visible_fraction": res["visible_fraction"],
        "first_close_lost_vision": res["first_close_lost_vision"],
        "first_close_empty": res["first_close_empty"],
        "final_margin_mm": res["final_margin_mm"],
        **tmet,
    }


def _build_tasks(run: str, which: str) -> list[dict[str, Any]]:
    suites = build_fault_suites()
    tasks: list[dict[str, Any]] = []

    # 0-deg raw baseline (no Plan A, no smoothing, no guard, no recovery)
    for seed in OFFICIAL_SEEDS:
        tasks.append({
            "run": run,
            "which": which,
            "suite": "suite_a_official",
            "condition": "ideal_raw_nosmooth",
            "angle_label": "0deg",
            "roll_offset_rad": 0.0,
            "faults": suites["ideal_raw"],
            "adapter_cfg": dict(RAW_IDEAL_ADAPTER_OFF),
            "start": None,
            "seed": seed,
            "use_recovery": False,
        })

    # Suite A official 10 seeds across 0, +90, -90 with real.yaml settings
    for label, roll in ANGLES:
        for seed in OFFICIAL_SEEDS:
            tasks.append({
                "run": run,
                "which": which,
                "suite": "suite_a_official",
                "condition": "ideal_realcfg",
                "angle_label": label,
                "roll_offset_rad": roll,
                "faults": suites["ideal_realcfg"],
                "adapter_cfg": {"grasp_roll_offset_rad": roll},
                "start": None,
                "seed": seed,
                "use_recovery": True,
            })

    # Suite A boundary 27-grid across 0, +90, -90 with real.yaml settings
    boundary_starts = [(x, y, yaw) for x in BOUNDARY_X for y in BOUNDARY_Y for yaw in BOUNDARY_YAW]
    for label, roll in ANGLES:
        for sx, sy, syaw in boundary_starts:
            tasks.append({
                "run": run,
                "which": which,
                "suite": "suite_a_boundary",
                "condition": "ideal_realcfg_boundary",
                "angle_label": label,
                "roll_offset_rad": roll,
                "faults": suites["ideal_realcfg"],
                "adapter_cfg": {"grasp_roll_offset_rad": roll},
                "start": (sx, sy, syaw),
                "seed": 0,
                "use_recovery": True,
            })

    # Suite B realistic faults (10 seeds 0..9 each)
    for cond_name in ("joint_db_day2", "day1_planA"):
        for label, roll in ANGLES:
            for seed in OFFICIAL_SEEDS:
                tasks.append({
                    "run": run,
                    "which": which,
                    "suite": "suite_b_faults",
                    "condition": cond_name,
                    "angle_label": label,
                    "roll_offset_rad": roll,
                    "faults": suites[cond_name],
                    "adapter_cfg": {"grasp_roll_offset_rad": roll},
                    "start": None,
                    "seed": seed,
                    "use_recovery": True,
                })

    return tasks


def _stat_summary(vals: list[float | None]) -> dict[str, float | None]:
    clean = [float(v) for v in vals if v is not None and not (isinstance(v, float) and math.isnan(v))]
    if not clean:
        return {"mean": None, "median": None, "p95": None, "max": None, "min": None, "n": 0}
    arr = np.asarray(clean, dtype=float)
    return {
        "mean": round(float(np.mean(arr)), 4),
        "median": round(float(np.median(arr)), 4),
        "p95": round(float(np.percentile(arr, 95)), 4),
        "max": round(float(np.max(arr)), 4),
        "min": round(float(np.min(arr)), 4),
        "n": int(len(arr)),
    }


def summarize_episodes(rows: list[dict[str, Any]]) -> dict[str, Any]:
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        grouped[(r["suite"], r["condition"], r["angle_label"])].append(r)

    summary: dict[str, Any] = {}
    for (suite, cond, angle), grp in sorted(grouped.items()):
        n = len(grp)
        succ = sum(1 for g in grp if g["success"])
        fgs = sum(1 for g in grp if g["first_grasp_success"])
        grasp_n = sum(1 for g in grp if g["grasped"])
        rec_total = sum(int(g["recovery_count"]) for g in grp)
        rec_eps = sum(1 for g in grp if int(g["recovery_count"]) > 0)
        within_roll = sum(1 for g in grp if g["within_roll_260_270"])

        end_reasons: dict[str, int] = defaultdict(int)
        for g in grp:
            end_reasons[str(g["end_reason"])] += 1

        key = f"{suite}__{cond}__{angle}"
        summary[key] = {
            "suite": suite,
            "condition": cond,
            "angle_label": angle,
            "roll_offset_rad": grp[0]["roll_offset_rad"],
            "n_episodes": n,
            "success_count": succ,
            "success_rate_pct": round(100.0 * succ / n, 2),
            "first_grasp_success_pct": round(100.0 * fgs / n, 2),
            "grasped_pct": round(100.0 * grasp_n / n, 2),
            "recovery_total": rec_total,
            "recovery_episodes": rec_eps,
            "within_roll_260_270_count": within_roll,
            "end_reasons": dict(sorted(end_reasons.items())),
            "pre_close_err_mm": _stat_summary([g["pre_close_err_mm"] for g in grp]),
            "cube_push_mm": _stat_summary([g["cube_push_mm"] for g in grp]),
            "max_abs_q_roll": _stat_summary([g["max_abs_q_roll"] for g in grp]),
            "min_q_roll": _stat_summary([g["min_q_roll"] for g in grp]),
            "max_q_roll": _stat_summary([g["max_q_roll"] for g in grp]),
            "max_dtgt_arm_rad": _stat_summary([g["max_dtgt_arm_rad"] for g in grp]),
            "max_dtgt_arm_approach_rad": _stat_summary([g["max_dtgt_arm_approach_rad"] for g in grp]),
            "dq_sign_rev": _stat_summary([g["dq_sign_rev"] for g in grp]),
            "ik_error_max_mm": _stat_summary([g["ik_error_max_mm"] for g in grp]),
            "time_to_success_s": _stat_summary([g["time_to_success_s"] for g in grp]),
        }
    return summary


def _measure_occlusion_grid(
    env: PickPlaceEnv,
    calib_sim: dict[str, Any],
    raw_det_cfg: dict[str, Any],
    filt_det_cfg: dict[str, Any],
    cube_xy: np.ndarray,
    gp_xy: tuple[float, float],
    heights: list[float],
    grid_heights: list[float],
    base_px_total: int,
    base_area_px: float,
    base_cube_px: np.ndarray,
    true_px: np.ndarray,
    open_grip: float,
    out_png: Path | None,
    title_prefix: str,
) -> list[dict[str, Any]]:
    """Evaluate top_view occlusion across roll angles and heights for a given grasp_point XY."""
    q_ready_base = ready_pose(env.cfg, env.kin)
    records: list[dict[str, Any]] = []
    grid_images: dict[tuple[str, float], dict[str, Any]] = {}

    for label, roll in ANGLES:
        q_pose = q_ready_base.copy()
        q_pose[ROLL_INDEX] = roll
        q_pose[GRIPPER_INDEX] = open_grip
        for z in heights:
            q_solve_in = q_pose.copy()
            q_solve_in[ROLL_INDEX] = roll
            q_solve_in[GRIPPER_INDEX] = open_grip
            q_pose, ik_err = env.kin.solve(q_solve_in, [gp_xy[0], gp_xy[1], z])
            q_pose[ROLL_INDEX] = roll
            q_pose[GRIPPER_INDEX] = open_grip

            env.data.qpos[env.jq] = q_pose
            env.data.qpos[env.cube_qadr : env.cube_qadr + 7] = (
                cube_xy[0], cube_xy[1], env.rest_z, 1.0, 0.0, 0.0, 0.0
            )
            mujoco.mj_forward(env.model, env.data)
            rgb = env.render("top_view")
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            mask = color_mask(bgr, SIM_HSV_RANGES)
            px_total = int(cv2.countNonZero(mask))
            vis_total_pct = 100.0 * px_total / max(base_px_total, 1)

            det_raw, _ = detect_cube_hsv(bgr, raw_det_cfg, calib_sim)
            det_filt, _ = detect_cube_hsv(bgr, filt_det_cfg, calib_sim)

            if det_raw is not None:
                vis_largest_pct = 100.0 * float(det_raw.area_px) / max(base_area_px, 1.0)
                d_xy_vec = det_raw.xy - cube_xy
                shift_mm = float(np.linalg.norm(d_xy_vec) * 1000.0)
                dx_mm = float(d_xy_vec[0] * 1000.0)
                dy_mm = float(d_xy_vec[1] * 1000.0)
                det_px = det_raw.pixel.copy()
            else:
                vis_largest_pct = 0.0
                shift_mm = None
                dx_mm = None
                dy_mm = None
                det_px = None

            rec = {
                "gp_xy": [round(float(gp_xy[0]), 4), round(float(gp_xy[1]), 4)],
                "d_xy_mm": round(float(np.linalg.norm(np.asarray(gp_xy) - cube_xy) * 1000.0), 1),
                "angle_label": label,
                "roll_offset_rad": roll,
                "z_m": z,
                "ik_err_mm": round(float(ik_err) * 1000.0, 3),
                "visible_total_pct": round(vis_total_pct, 2),
                "visible_largest_pct": round(vis_largest_pct, 2),
                "centroid_shift_mm": round(shift_mm, 2) if shift_mm is not None else None,
                "dx_mm": round(dx_mm, 2) if dx_mm is not None else None,
                "dy_mm": round(dy_mm, 2) if dy_mm is not None else None,
                "filtered_detected": bool(det_filt is not None),
            }
            records.append(rec)
            if z in grid_heights:
                grid_images[(label, z)] = {
                    "rgb": rgb,
                    "det_px": det_px,
                    "rec": rec,
                }

    if out_png is not None:
        cx, cy = int(round(base_cube_px[0])), int(round(base_cube_px[1]))
        half_crop = 105
        x0, x1 = max(0, cx - half_crop), min(640, cx + half_crop)
        y0, y1 = max(0, cy - half_crop), min(480, cy + half_crop)

        fig, axes = plt.subplots(len(grid_heights), len(ANGLES), figsize=(11.5, 11.0), dpi=140)
        for r_idx, z in enumerate(grid_heights):
            for c_idx, (label, roll) in enumerate(ANGLES):
                ax = axes[r_idx, c_idx]
                item = grid_images[(label, z)]
                crop = item["rgb"][y0:y1, x0:x1]
                ax.imshow(crop)
                ax.plot(true_px[0] - x0, true_px[1] - y0, marker="+", color="cyan", markersize=11, markeredgewidth=1.8)
                if item["det_px"] is not None:
                    ax.plot(item["det_px"][0] - x0, item["det_px"][1] - y0, marker="o", fillstyle="none", color="red", markersize=9, markeredgewidth=1.8)
                rec = item["rec"]
                sh_txt = f"{rec['centroid_shift_mm']:.1f}mm" if rec["centroid_shift_mm"] is not None else "LOST"
                filt_txt = "OK" if rec["filtered_detected"] else "DROP"
                ax.set_title(
                    f"{label} ({roll:+.2f} rad), z={z:.3f}m\n"
                    f"vis={rec['visible_total_pct']:.0f}% (max {rec['visible_largest_pct']:.0f}%), "
                    f"shift={sh_txt}, filt={filt_txt}",
                    fontsize=9,
                )
                ax.set_xticks([])
                ax.set_yticks([])

        fig.suptitle(
            f"{title_prefix} | cube=(0.303, 0.000), gp=({gp_xy[0]:.3f}, {gp_xy[1]:.3f}), gripper={open_grip:.2f} rad\n"
            f"(cyan '+' = true cube center, red 'o' = detected centroid; baseline area={base_area_px:.0f} px)",
            fontsize=10.5,
        )
        fig.tight_layout()
        fig.savefig(out_png, bbox_inches="tight")
        plt.close(fig)

    return records


def run_occlusion_comparison(run: str, out_dir: Path) -> dict[str, Any]:
    """Render MuJoCo top_view at approach heights for 0, +90, -90 deg and compute occlusion metrics."""
    cfg, _ = load_run_bundle(run, which="best")
    real_cfg = load_real_config()
    det_r = real_cfg["detector"]

    env = PickPlaceEnv(config=cfg, render_mode="rgb_array", render_size=(640, 480))
    try:
        cube_xy = np.array([0.303, 0.000], dtype=float)
        cube_yaw = 0.0
        # Reset first so MuJoCo camera xpos/xmat are populated before calibration
        env.reset(seed=0, options={"cube_xy": cube_xy.tolist(), "cube_yaw": cube_yaw})
        calib_sim = build_sim_calibration(env)
        homog_path = ROOT / det_r["homography"]
        if homog_path.exists():
            real_calib = load_homography(str(homog_path))
            rho_real = px_per_m2_at_top(real_calib, (0.303, 0.0), float(det_r["cube_top_height_m"]))
            rho_sim = px_per_m2_at_top(calib_sim, (0.303, 0.0), float(det_r["cube_top_height_m"]))
            area_scale = rho_sim / rho_real
        else:
            area_scale = 0.6

        raw_det_cfg = {
            "hsv_ranges": SIM_HSV_RANGES,
            "min_area_px": 10,
            "max_area_px": 5000,
            "cube_top_height_m": float(det_r["cube_top_height_m"]),
        }
        filt_det_cfg = {
            "hsv_ranges": SIM_HSV_RANGES,
            "min_area_px": float(det_r["label_assist"]["min_area_px"]) * area_scale,
            "max_area_px": float(det_r["label_assist"]["max_area_px"]) * area_scale,
            "max_aspect_ratio": float(det_r["label_assist"]["max_aspect_ratio"]),
            "min_fill_ratio": float(det_r["label_assist"]["min_fill_ratio"]),
            "cube_top_height_m": float(det_r["cube_top_height_m"]),
        }

        # Unobstructed baseline (retract arm out of view)
        env.data.qpos[env.jq[1]] = -1.2
        mujoco.mj_forward(env.model, env.data)
        base_rgb = env.render("top_view")
        base_bgr = cv2.cvtColor(base_rgb, cv2.COLOR_RGB2BGR)
        base_mask = color_mask(base_bgr, SIM_HSV_RANGES)
        base_px_total = int(cv2.countNonZero(base_mask))
        det_base, _ = detect_cube_hsv(base_bgr, raw_det_cfg, calib_sim)
        if det_base is None:
            raise RuntimeError("Failed to detect unobstructed baseline cube in top_view")
        base_area_px = float(det_base.area_px)
        base_cube_px = det_base.pixel.copy()

        # Project true cube center to pixel coordinates
        H_inv = np.linalg.inv(np.asarray(calib_sim["H"], dtype=float))
        h_cam = float(calib_sim["camera_height_m"])
        nadir = np.asarray(calib_sim["camera_nadir_xy"], dtype=float)
        k = 1.0 - float(det_r["cube_top_height_m"]) / h_cam
        apparent_top_xy = nadir + (cube_xy - nadir) / k
        v = H_inv @ np.array([apparent_top_xy[0], apparent_top_xy[1], 1.0])
        true_px = (v[:2] / v[2]).astype(float)

        heights = [0.080, 0.055, 0.035, 0.020]
        grid_heights = [0.055, 0.035, 0.020]
        open_grip = float(cfg["robot"]["gripper_open_rad"]) + float(real_cfg["runner"].get("gripper_open_boost_rad", 0.0))

        centered_records = _measure_occlusion_grid(
            env, calib_sim, raw_det_cfg, filt_det_cfg, cube_xy,
            gp_xy=(0.303, 0.000), heights=heights, grid_heights=grid_heights,
            base_px_total=base_px_total, base_area_px=base_area_px,
            base_cube_px=base_cube_px, true_px=true_px, open_grip=open_grip,
            out_png=out_dir / "occlusion_compare.png",
            title_prefix="Centered Top-View Occlusion (d_xy=0 mm)",
        )

        approach_records: list[dict[str, Any]] = []
        for gx, png_name, lbl in [
            (0.268, None, "Approach (d_xy=35 mm)"),
            (0.278, out_dir / "occlusion_compare_approach.png", "Approach Top-View Occlusion (d_xy=25 mm)"),
        ]:
            approach_records.extend(_measure_occlusion_grid(
                env, calib_sim, raw_det_cfg, filt_det_cfg, cube_xy,
                gp_xy=(gx, 0.000), heights=heights, grid_heights=grid_heights,
                base_px_total=base_px_total, base_area_px=base_area_px,
                base_cube_px=base_cube_px, true_px=true_px, open_grip=open_grip,
                out_png=png_name,
                title_prefix=lbl,
            ))

        return {
            "baseline_px_total": base_px_total,
            "baseline_area_px": round(base_area_px, 2),
            "area_scale_sim_over_real": round(float(area_scale), 4),
            "open_gripper_rad": round(open_grip, 4),
            "records": centered_records,
            "approach_offset_records": approach_records,
        }
    finally:
        env.close()


def main() -> None:
    ap = argparse.ArgumentParser(description="Benchmark horizontal grasp roll offsets.")
    ap.add_argument("--run", default="A_sym_v8")
    ap.add_argument("--which", default="best")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", default="reports/horizontal_grasp")
    ap.add_argument("--skip-episodes", action="store_true")
    ap.add_argument("--skip-occlusion", action="store_true")
    args = ap.parse_args()

    workers = max(1, min(6, int(args.workers)))
    out_dir = Path(args.out)
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    summary_path = out_dir / "summary.yaml"
    existing_doc: dict[str, Any] = {}
    if summary_path.exists():
        existing_doc = yaml.safe_load(summary_path.read_text(encoding="utf-8")) or {}

    summary_doc: dict[str, Any] = {
        "run": args.run,
        "which": args.which,
        "workers": workers,
        "dq_sign_eps_rad": DQ_SIGN_EPS_RAD,
        "acceptance_roll_band_rad": list(ACCEPTANCE_ROLL_BAND),
        "joint_roll_limits_rad": list(JOINT_ROLL_LIMITS),
    }

    t0 = time.perf_counter()
    if args.skip_episodes and "episodes_summary" in existing_doc:
        summary_doc["episodes_summary"] = existing_doc["episodes_summary"]
        if "episode_elapsed_s" in existing_doc:
            summary_doc["episode_elapsed_s"] = existing_doc["episode_elapsed_s"]
    if not args.skip_episodes:
        tasks = _build_tasks(args.run, args.which)
        print(f"Running {len(tasks)} episodes across {workers} workers...", flush=True)
        ctx = multiprocessing.get_context("spawn")
        results: list[dict[str, Any]] = []
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=workers,
            mp_context=ctx,
            initializer=_init_worker,
            initargs=(args.run,),
        ) as ex:
            for idx, res in enumerate(ex.map(_run_task, tasks), 1):
                results.append(res)
                if idx % 30 == 0 or idx == len(tasks):
                    print(f"  completed {idx}/{len(tasks)} ({time.perf_counter() - t0:.1f}s)", flush=True)

        csv_path = out_dir / "episodes.csv"
        fieldnames = list(results[0].keys())
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(results)

        summary_doc["episodes_summary"] = summarize_episodes(results)
        summary_doc["episode_elapsed_s"] = round(time.perf_counter() - t0, 2)

    if args.skip_occlusion and "occlusion_comparison" in existing_doc:
        summary_doc["occlusion_comparison"] = existing_doc["occlusion_comparison"]
        if "occlusion_elapsed_s" in existing_doc:
            summary_doc["occlusion_elapsed_s"] = existing_doc["occlusion_elapsed_s"]
    if not args.skip_occlusion:
        t_occ = time.perf_counter()
        print("Running top-view occlusion comparison...", flush=True)
        occ_summary = run_occlusion_comparison(args.run, out_dir)
        summary_doc["occlusion_comparison"] = occ_summary
        summary_doc["occlusion_elapsed_s"] = round(time.perf_counter() - t_occ, 2)

    summary_path = out_dir / "summary.yaml"
    with summary_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(summary_doc, f, allow_unicode=True, sort_keys=False)
    print(f"Done in {time.perf_counter() - t0:.1f}s. Saved to {out_dir.relative_to(ROOT)}", flush=True)


if __name__ == "__main__":
    main()
