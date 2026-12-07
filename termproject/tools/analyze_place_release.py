"""Post-grasp carry, goal placement, and release failure analyzer (Phase A read-only tool).

Provides:
  1. Real-log timeline & joint-stall/saturation diagnostics across logs/real/20261207_*.csv.
  2. Counterfactual offline replay on 20261207_220050_trial1.csv and 20261207_215300_trial1.csv
     testing H1 (obs offset/yaw/margin), H3 (open_hold), H4 (release hysteresis/latch), H5 (re-sighting).
  3. In-memory RealRunnerAdapter & RecoveryWrapper prototypes benchmarked on sim_faults
     (ideal, joint_db_day2, day1_planA; 0deg, +90deg, -90deg; workers <= 4) with detailed
     post-grasp carry/place/release metrics.

Usage (from termproject/):
  MUJOCO_GL=glfw python -m tools.analyze_place_release --logs
  MUJOCO_GL=glfw python -m tools.analyze_place_release --replay
  MUJOCO_GL=glfw python -m tools.analyze_place_release --bench --workers 4
  MUJOCO_GL=glfw python -m tools.analyze_place_release --all --workers 4
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
import concurrent.futures
import copy
import csv
import json
import math
import multiprocessing
import sys
from pathlib import Path
from typing import Any, Optional, Sequence

import mujoco
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pickplace.controller import PolicyCore  # noqa: E402
from pickplace.env import DEFAULT_MODEL  # noqa: E402
from pickplace.geometry import bottom_corners, fold_quarter, region_margin  # noqa: E402
from pickplace.kinematics import GRIPPER_INDEX, JOINT_NAMES, ROLL_INDEX, ArmKinematics  # noqa: E402
from real.policy_runner import (  # noqa: E402
    OBS_CUBE_REL_XY,
    RealRunnerAdapter,
    _ObsGripRemapModel,
    runner_ready_pose,
)
from real.recovery import RecoveryWrapper  # noqa: E402
from tools.replay_counterfactual import ACTION_COLS, build_core, load_runner_cfg  # noqa: E402
from tools.sim_faults import (  # noqa: E402
    PRESETS,
    RealisticSimRobot,
    build_adapter_cfg,
    build_fault_components,
    load_run_bundle,
)

REAL_LOG_DIR = ROOT / "logs" / "real"
GOAL_XY = np.array([0.39, 0.0], dtype=float)
GOAL_REST_Z = 0.00765  # -0.0048495945 + 0.0125


def _f(row: dict[str, str], key: str, default: float = 0.0) -> float:
    val = row.get(key, "")
    return float(val) if val not in ("", None) else default


def _i(row: dict[str, str], key: str) -> int:
    val = row.get(key, "")
    return int(float(val)) if val not in ("", None) else 0


# =============================================================================
# 1. Real-Log Scanner & Phase Timeline Extractor
# =============================================================================

def analyze_real_log_detail(path: Path, kin: ArmKinematics) -> dict[str, Any]:
    """Extract pre/post-grasp timeline, joint stalls, saturation, ik spikes, and goal tracking."""
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return {"file": path.name, "rows": 0}

    n = len(rows)
    ts = np.array([_f(r, "t") for r in rows], dtype=float)
    qs = np.array([[_f(r, f"q_{jn}") for jn in JOINT_NAMES] for r in rows], dtype=float)
    tgts = np.array([[_f(r, f"tgt_{jn}") for jn in JOINT_NAMES] for r in rows], dtype=float)
    vis = np.array([_i(r, "cube_visible") for r in rows], dtype=int)
    est = np.array([[_f(r, "est_x"), _f(r, "est_y"), _f(r, "est_z")] for r in rows], dtype=float)
    acts = np.array([[_f(r, k) for k in ACTION_COLS] for r in rows], dtype=float)
    grasped_est = np.array([_i(r, "grasped_est") for r in rows], dtype=int)
    remap = np.array([_i(r, "grasp_obs_remap") for r in rows], dtype=int) if "grasp_obs_remap" in rows[0] else np.zeros(n, int)
    ik_err = np.array([_f(r, "ik_error") for r in rows], dtype=float)
    rec_state = [r.get("recovery_state", "POLICY") or "POLICY" for r in rows]
    rec_cnt = max((_i(r, "recovery_count") for r in rows), default=0)

    trims = np.array([
        [_f(r, "trim_pan"), _f(r, "trim_lift"), _f(r, "trim_elbow"), _f(r, "trim_wflex"), _f(r, "trim_wroll")]
        for r in rows
    ], dtype=float)

    gps = np.array([kin.fk(q)["grasp_point"] for q in qs], dtype=float)

    # Grasp/lift/carry/goal indicators
    close_idxs = np.where(acts[:, 4] > 0.0)[0]
    first_close_idx = int(close_idxs[0]) if len(close_idxs) else None
    grasp_idxs = np.where(grasped_est == 1)[0]
    remap_idxs = np.where(remap == 1)[0]

    max_gp_z_after_grasp_mm = None
    if len(grasp_idxs) > 0:
        max_gp_z_after_grasp_mm = float(gps[grasp_idxs[0]:, 2].max() * 1000.0)

    goal_dists_mm = np.linalg.norm(est[:, :2] - GOAL_XY[None, :], axis=1) * 1000.0
    min_goal_dist_mm = float(goal_dists_mm.min())
    min_goal_idx = int(np.argmin(goal_dists_mm))
    reached_goal_25mm = bool(len(grasp_idxs) > 0 and goal_dists_mm[grasp_idxs[0]:].min() <= 25.0)

    # Post-grasp metrics (from first grasped_est==1 or first close)
    pg_start = int(grasp_idxs[0]) if len(grasp_idxs) > 0 else first_close_idx
    joint_stalls: dict[str, float] = {}
    sat_wflex_ticks = 0
    sat_wroll_ticks = 0
    ik_gt_05_ticks = 0
    max_ik_mm = float(ik_err.max())
    post_grasp_neg_grip = 0
    post_grasp_neg_grip_after_remap = 0

    if pg_start is not None:
        dt = float(np.median(np.diff(ts))) if n > 1 else 0.05
        # Joint stall: |dq| < 0.002 while |tgt - q| > 0.025 (deadband lockup proxy)
        for j_idx, j_name in enumerate(JOINT_NAMES[:5]):
            cur_s = 0.0
            max_s = 0.0
            for k in range(max(1, pg_start), n):
                if rec_state[k] != "POLICY":
                    cur_s = 0.0
                    continue
                dq = abs(qs[k, j_idx] - qs[k - 1, j_idx])
                err = abs(tgts[k, j_idx] - qs[k, j_idx])
                if dq < 0.002 and err > 0.025:
                    cur_s += dt
                    if cur_s > max_s:
                        max_s = cur_s
                else:
                    cur_s = 0.0
            joint_stalls[j_name] = round(max_s, 2)

        sat_wflex_ticks = int(np.sum((qs[pg_start:, 3] >= 1.64) | (tgts[pg_start:, 3] >= 1.656)))
        sat_wflex_tgt_ticks = int(np.sum(tgts[pg_start:, 3] >= 1.658))
        sat_wroll_ticks = int(np.sum((qs[pg_start:, 4] <= -2.70) | (qs[pg_start:, 4] >= 2.75)))
        ik_gt_05_ticks = int(np.sum(ik_err[pg_start:] > 0.5))
        post_grasp_neg_grip = int(np.sum(acts[pg_start:, 4] <= 0.0))
        if len(remap_idxs) > 0:
            post_grasp_neg_grip_after_remap = int(np.sum(acts[remap_idxs[0]:, 4] <= 0.0))
        # Also measure deadband stalls (|dq| < 0.002 while 0.005 < |tgt-q| <= 0.045) & max lag
        db_stalls_s: dict[str, float] = {}
        max_lag_rad: dict[str, float] = {}
        for j_idx, j_name in enumerate(JOINT_NAMES[:5]):
            cur_db = 0.0
            max_db = 0.0
            lags = []
            for k in range(max(1, pg_start), n):
                if rec_state[k] != "POLICY":
                    cur_db = 0.0
                    continue
                dq = abs(qs[k, j_idx] - qs[k - 1, j_idx])
                err = abs(tgts[k, j_idx] - qs[k, j_idx])
                lags.append(float(tgts[k, j_idx] - qs[k, j_idx]))
                if dq < 0.002 and 0.005 < err <= 0.045:
                    cur_db += dt
                    if cur_db > max_db:
                        max_db = cur_db
                else:
                    cur_db = 0.0
            db_stalls_s[j_name] = round(max_db, 2)
            max_lag_rad[j_name] = round(float(max(lags, key=abs)) if lags else 0.0, 3)
    else:
        sat_wflex_tgt_ticks = 0
        db_stalls_s = {}
        max_lag_rad = {}

    return {
        "file": path.name,
        "cols": len(rows[0]),
        "rows": n,
        "duration_s": round(float(ts[-1] - ts[0]), 2) if n > 1 else 0.0,
        "rec_cnt": rec_cnt,
        "first_close_t": round(float(ts[first_close_idx]), 3) if first_close_idx is not None else None,
        "grasped_ticks": int(len(grasp_idxs)),
        "remap_ticks": int(len(remap_idxs)),
        "q_grip_med_grasped": round(float(np.median(qs[grasp_idxs, GRIPPER_INDEX])), 4) if len(grasp_idxs) else None,
        "max_gp_z_mm": round(max_gp_z_after_grasp_mm, 1) if max_gp_z_after_grasp_mm is not None else None,
        "min_goal_dist_mm": round(min_goal_dist_mm, 1),
        "t_min_goal_s": round(float(ts[min_goal_idx]), 3),
        "est_at_min_goal": [round(float(v), 4) for v in est[min_goal_idx]],
        "gp_z_at_min_goal_mm": round(float(gps[min_goal_idx, 2] * 1000.0), 1),
        "reached_goal_25mm": reached_goal_25mm,
        "joint_stalls_s": joint_stalls,
        "db_stalls_s": db_stalls_s,
        "max_lag_rad": max_lag_rad,
        "sat_wflex_ticks": sat_wflex_ticks,
        "sat_wflex_tgt_ticks": sat_wflex_tgt_ticks,
        "sat_wroll_ticks": sat_wroll_ticks,
        "ik_gt_05_ticks": ik_gt_05_ticks,
        "max_ik_mm": round(max_ik_mm, 2),
        "post_grasp_neg_grip": post_grasp_neg_grip,
        "post_remap_neg_grip": post_grasp_neg_grip_after_remap,
        "max_abs_trim": [round(float(v), 4) for v in np.max(np.abs(trims), axis=0)],
    }


def print_phase_timeline(path: Path, kin: ArmKinematics) -> None:
    """Print detailed phase timeline for key post-grasp trials (215300, 220050, 214253)."""
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    print(f"\n--- Timeline: {path.name} ({len(rows)} rows, {len(rows[0])} cols) ---")
    prev_phase = None
    for idx, r in enumerate(rows):
        t = _f(r, "t")
        q = np.array([_f(r, f"q_{jn}") for jn in JOINT_NAMES], dtype=float)
        tgt = np.array([_f(r, f"tgt_{jn}") for jn in JOINT_NAMES], dtype=float)
        gp = kin.fk(q)["grasp_point"]
        est = np.array([_f(r, "est_x"), _f(r, "est_y"), _f(r, "est_z")], dtype=float)
        a = [_f(r, k) for k in ACTION_COLS]
        gr = _i(r, "grasped_est")
        rm = _i(r, "grasp_obs_remap")
        hc = _i(r, "hold_close")
        ik = _f(r, "ik_error")
        d_goal = float(np.linalg.norm(est[:2] - GOAL_XY)) * 1000.0

        # Determine coarse phase
        if r.get("recovery_state", "POLICY") != "POLICY":
            phase = f"REC:{r['recovery_state']}"
        elif rm == 1 and d_goal < 25.0 and gp[2] < 0.025:
            phase = "GOAL_DESCENT"
        elif rm == 1 and d_goal < 25.0:
            phase = "AT_GOAL_HIGH"
        elif rm == 1 and gp[2] > 0.025:
            phase = "CARRY"
        elif rm == 1:
            phase = "LIFT_START"
        elif hc == 1:
            phase = "CLOSE_HOLD"
        elif gr == 1:
            phase = "GRASPED_NO_REMAP"
        else:
            phase = "APPROACH"

        # Log phase transitions and notable events (saturation, ik spike, re-lift, 1Hz snapshots in post-grasp)
        notable = (
            phase != prev_phase
            or (gr == 1 and idx % 20 == 0)
            or ik > 0.3
            or (rm == 1 and a[4] <= 0.25)
            or (rm == 1 and phase == "GOAL_DESCENT" and idx % 4 == 0)
        )
        if notable:
            print(
                f"  r={idx:3d} t={t:6.3f} [{phase:16s}] "
                f"gp=({gp[0]:.3f},{gp[1]:+.3f},{gp[2]*1000:4.1f}mm) "
                f"est=({est[0]:.3f},{est[1]:+.3f},{est[2]*1000:4.1f}mm) dG={d_goal:4.1f}mm | "
                f"q=[{q[1]:+.2f},{q[2]:+.2f},{q[3]:+.2f},{q[4]:+.2f},g={q[5]:+.3f}] | "
                f"a=[{a[0]:+.2f},{a[1]:+.2f},{a[2]:+.2f},{a[3]:+.2f},{a[4]:+.2f}] "
                f"ik={ik:.2f} trim=({ _f(r,'trim_lift'):+.3f},{ _f(r,'trim_elbow'):+.3f},{ _f(r,'trim_wflex'):+.3f})"
            )
        prev_phase = phase


def run_log_scan() -> list[dict[str, Any]]:
    kin = ArmKinematics(DEFAULT_MODEL)
    files = sorted(REAL_LOG_DIR.glob("20261207_*_trial*.csv"))
    summaries = []
    print("=== 20261207 Real Trials Summary ===")
    for p in files:
        s = analyze_real_log_detail(p, kin)
        summaries.append(s)
        print(
            f"{s['file']:28s} cols={s['cols']:2d} rec={s['rec_cnt']} "
            f"close={str(s['first_close_t']):>6s} grasped={s['grasped_ticks']:3d} remap={s['remap_ticks']:3d} "
            f"maxZ={str(s['max_gp_z_mm']):>5s}mm minGoal={s['min_goal_dist_mm']:5.1f}mm@{s['t_min_goal_s']:5.2f}s "
            f"wflexSat={s['sat_wflex_ticks']:3d}(tgt={s['sat_wflex_tgt_ticks']:3d}) wrollSat={s['sat_wroll_ticks']:3d} ik>0.5={s['ik_gt_05_ticks']:3d} "
            f"stalls={s['joint_stalls_s']} db_stalls={s['db_stalls_s']} max_lag={s['max_lag_rad']}"
        )
    for fname in ("20261207_214253_trial1.csv", "20261207_215300_trial1.csv", "20261207_220050_trial1.csv"):
        p = REAL_LOG_DIR / fname
        if p.exists():
            print_phase_timeline(p, kin)
    return summaries


# =============================================================================
# 2. Counterfactual Offline Replay on 220050 & 215300 (H1, H3, H4, H5)
# =============================================================================

def _make_obs_with_mods(
    core: PolicyCore,
    q: np.ndarray,
    cxy: Optional[np.ndarray],
    cyaw: Optional[float],
    remap: bool,
    remap_target: float,
    recenter_mode: str = "none",
    zero_place_align: bool = False,
    force_goal_margin: Optional[tuple[float, float]] = None,
    override_cube_z: Optional[float] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute PolicyCore observation and apply counterfactual modifications."""
    obs = core.observe(q, cxy, cyaw)
    o = obs.copy()
    if remap:
        o[GRIPPER_INDEX] = float(remap_target)
    if recenter_mode == "xy_only":
        # Current real.yaml _ObsGripRemapModel behavior: zeroes obs[16:18] only
        o[OBS_CUBE_REL_XY] = 0.0
    elif recenter_mode == "consistent_gp":
        # Shift cube_est xy to gp xy consistently across cube_xyz, cube-gp, goal-cube, margin
        gp_xy = o[6:8].copy()
        goal_xy = GOAL_XY
        o[11:13] = gp_xy
        o[16:18] = 0.0
        o[19:21] = goal_xy - gp_xy
        # Recompute goal_margin for shifted cube_xy
        cube_yaw = core.last["cube_yaw_est"]
        extent = core.cube_half * (abs(math.cos(cube_yaw)) + abs(math.sin(cube_yaw)))
        dx = abs(float(gp_xy[0]) - float(goal_xy[0])) + extent
        dy = abs(float(gp_xy[1]) - float(goal_xy[1])) + extent
        m = float(core.goal_half - max(dx, dy))
        o[30] = float(np.clip(m / core.goal_half, -2.0, 1.0))
        o[31] = float(m >= 0.001)
    elif recenter_mode == "consistent_cube":
        # Keep cube_xyz at est_xy, shift goal-gp to match goal-cube (virtually aligns gp to cube)
        o[16:18] = 0.0
        o[22:24] = o[19:21]
    if override_cube_z is not None:
        dz_old = o[13]
        o[13] = override_cube_z
        o[18] = o[13] - o[8]
        o[21] = core.goal_xyz[2] - o[13]
        _ = dz_old
    if zero_place_align and len(o) > 29:
        o[29] = 0.0
    if force_goal_margin is not None and len(o) > 31:
        o[30] = float(force_goal_margin[0])
        o[31] = float(force_goal_margin[1])
    return obs, o.astype(np.float32)


def run_counterfactual_replay() -> dict[str, Any]:
    """Run H1/H3/H4 counterfactuals on 20261207_220050_trial1.csv and 20261207_215300_trial1.csv."""
    rcfg = load_runner_cfg(ROOT / "real/config/real.yaml")
    rn = rcfg["runner"]
    remap_target = float(rn.get("grasp_obs_target", 0.02))
    cfg, model, core = build_core(rn["run"], rn["which"])

    p_220050 = REAL_LOG_DIR / "20261207_220050_trial1.csv"
    rows = list(csv.DictReader(p_220050.open(encoding="utf-8")))

    print("\n=== Counterfactual Replay on 20261207_220050_trial1.csv ===")

    # 1) Compare full-trajectory replay across recenter modes (open-loop over logged q)
    modes = ["none", "xy_only", "consistent_cube", "consistent_gp"]
    mode_results = {}
    for mode in modes:
        core.reset()
        first_open_t = None
        carry_open_ticks = 0  # t < 15.0s
        goal_open_ticks = 0   # t >= 15.0s
        flicker_transitions = 0
        prev_open = False
        actions_window = []
        for i, r in enumerate(rows):
            t = _f(r, "t")
            q = np.array([_f(r, f"q_{jn}") for jn in JOINT_NAMES], dtype=float)
            use_vis = _i(r, "cube_visible") == 1 and _i(r, "vision_frozen") == 0
            cxy = np.array([_f(r, "cube_x"), _f(r, "cube_y")]) if use_vis else None
            cyaw = _f(r, "cube_yaw") if use_vis else None
            core.steps = i
            remap = _i(r, "grasp_obs_remap") == 1
            _, o_in = _make_obs_with_mods(
                core, q, cxy, cyaw, remap=remap, remap_target=remap_target,
                recenter_mode=(mode if remap else "none"),
            )
            act, _ = model.predict(o_in, deterministic=True)
            act = np.asarray(act, dtype=float)
            is_open = bool(act[4] <= 0.0)
            if remap and is_open:
                if first_open_t is None:
                    first_open_t = t
                if t < 15.0:
                    carry_open_ticks += 1
                else:
                    goal_open_ticks += 1
            if i > 0 and remap and is_open != prev_open:
                flicker_transitions += 1
            prev_open = is_open
            if 16.0 <= t <= 17.5:
                actions_window.append((round(t, 3), [round(float(x), 3) for x in act]))
            core.grip_closed_cmd = bool(act[4] > 0.0)
            core.steps += 1
        mode_results[mode] = {
            "first_open_t": first_open_t,
            "carry_open_ticks": carry_open_ticks,
            "goal_open_ticks": goal_open_ticks,
            "flicker_transitions": flicker_transitions,
            "window_16_175": actions_window[:12],
        }
        print(
            f"  Mode={mode:16s} | first_open_t={first_open_t} | "
            f"carry_open={carry_open_ticks} | goal_open={goal_open_ticks} | flickers={flicker_transitions}"
        )

    # 2) Detailed H1 component ablation at goal arrival t=16.147..17.297 (rows 324..347)
    print("\n--- H1 Component Sensitivity at Goal Descent (220050 t=16.147..16.997) ---")
    # Build reference state up to row 324
    def eval_at_row(target_row: int, **mod_kwargs) -> np.ndarray:
        core.reset()
        for i in range(target_row + 1):
            r = rows[i]
            q = np.array([_f(r, f"q_{jn}") for jn in JOINT_NAMES], dtype=float)
            use_vis = _i(r, "cube_visible") == 1 and _i(r, "vision_frozen") == 0
            cxy = np.array([_f(r, "cube_x"), _f(r, "cube_y")]) if use_vis else None
            cyaw = _f(r, "cube_yaw") if use_vis else None
            core.steps = i
            remap = _i(r, "grasp_obs_remap") == 1
            if i < target_row:
                obs = core.observe(q, cxy, cyaw)
                if remap:
                    obs[GRIPPER_INDEX] = remap_target
                act, _ = model.predict(obs, deterministic=True)
                core.grip_closed_cmd = bool(act[4] > 0.0)
                core.steps += 1
            else:
                _, o_in = _make_obs_with_mods(core, q, cxy, cyaw, remap=remap, remap_target=remap_target, **mod_kwargs)
                act, _ = model.predict(o_in, deterministic=True)
                return np.asarray(act, dtype=float)
        return np.zeros(5)

    for row_idx in (324, 325, 330, 339):  # 16.147, 16.197, 16.447, 16.897
        t_val = _f(rows[row_idx], "t")
        print(f"  @ t={t_val:.3f}s (row {row_idx}):")
        variants = [
            ("logged_baseline", dict(recenter_mode="none")),
            ("recenter_xy_only", dict(recenter_mode="xy_only")),
            ("recenter_consist_cube", dict(recenter_mode="consistent_cube")),
            ("recenter_consist_gp", dict(recenter_mode="consistent_gp")),
            ("cube_z=0.008", dict(recenter_mode="none", override_cube_z=0.008)),
            ("recenter_xy+cube_z=0.008", dict(recenter_mode="xy_only", override_cube_z=0.008)),
            ("recenter_xy+align0", dict(recenter_mode="xy_only", zero_place_align=True)),
            ("recenter_xy+margin1.0", dict(recenter_mode="xy_only", force_goal_margin=(1.0, 1.0))),
        ]
        for label, kw in variants:
            a = eval_at_row(row_idx, **kw)
            print(f"    {label:24s}: dx={a[0]:+.3f} dy={a[1]:+.3f} dz={a[2]:+.3f} dyaw={a[3]:+.3f} grip={a[4]:+.3f}")

    # 3) Demonstrate H3/H4 bug in current RealRunnerAdapter when a_grip flips < 0 at t=16.147
    print("\n--- H3/H4 Release Transition Check on 220050 (RealRunnerAdapter at t=16.097..16.497) ---")
    rn_cfg = dict(rn)
    adapter = RealRunnerAdapter(core, core.kin, runner_ready_pose(cfg, core.kin, rn_cfg), rn_cfg)
    adapter.reset()
    # Replay up to row 323 using logged q, then run rows 324..332 feeding slow jaw opening (0.17 -> +0.029 rad/tick)
    chatter_trace = []
    q_sim = None
    for i in range(334):
        r = rows[i]
        t = _f(r, "t")
        q = np.array([_f(r, f"q_{jn}") for jn in JOINT_NAMES], dtype=float)
        if i >= 325 and q_sim is not None:
            q[GRIPPER_INDEX] = q_sim[GRIPPER_INDEX]
        use_vis = _i(r, "cube_visible") == 1 and _i(r, "vision_frozen") == 0
        cxy = np.array([_f(r, "cube_x"), _f(r, "cube_y")]) if use_vis else None
        cyaw = _f(r, "cube_yaw") if use_vis else None
        q_cmd, q_tgt, act, info, meta = adapter.step(t, q, cxy, cyaw)
        if i >= 323:
            chatter_trace.append((round(t, 3), round(float(q[5]), 3), round(float(act[0]), 3),
                                  round(float(act[2]), 3), round(float(act[4]), 3),
                                  int(meta["grasp_obs_remap"]), int(meta["grasp_obs_recenter"]),
                                  round(float(q_cmd[5]), 3)))
        # Simulate slow STS3215 jaw motion toward q_tgt[5] (~0.54 rad/s * 0.05s = 0.027 rad/tick)
        if q_sim is None:
            q_sim = q.copy()
        else:
            q_sim = q.copy()
        step_g = np.clip(q_tgt[GRIPPER_INDEX] - q_sim[GRIPPER_INDEX], -0.027, 0.027)
        q_sim[GRIPPER_INDEX] += step_g

    print("  (t, q_grip, a_dx, a_dz, a_grip, remap, recenter, q_cmd_g):")
    for row_t in chatter_trace:
        print(f"    {row_t}")

    # 4) Offline counterfactual replay on 20261207_215300_trial1.csv (H2/H5 check)
    p_215300 = REAL_LOG_DIR / "20261207_215300_trial1.csv"
    rows_2153 = list(csv.DictReader(p_215300.open(encoding="utf-8")))
    print("\n=== Counterfactual Replay on 20261207_215300_trial1.csv ===")
    res_2153 = {}
    for mode in ("none", "xy_only", "consistent_cube"):
        core.reset()
        first_open_t = None
        carry_open = 0
        for i, r in enumerate(rows_2153):
            t = _f(r, "t")
            q = np.array([_f(r, f"q_{jn}") for jn in JOINT_NAMES], dtype=float)
            use_vis = _i(r, "cube_visible") == 1 and _i(r, "vision_frozen") == 0
            cxy = np.array([_f(r, "cube_x"), _f(r, "cube_y")]) if use_vis else None
            cyaw = _f(r, "cube_yaw") if use_vis else None
            core.steps = i
            remap = _i(r, "grasp_obs_remap") == 1
            _, o_in = _make_obs_with_mods(
                core, q, cxy, cyaw, remap=remap, remap_target=remap_target,
                recenter_mode=(mode if remap else "none"),
            )
            act, _ = model.predict(o_in, deterministic=True)
            act = np.asarray(act, dtype=float)
            if remap and act[4] <= 0.0:
                if first_open_t is None:
                    first_open_t = t
                carry_open += 1
            core.grip_closed_cmd = bool(act[4] > 0.0)
            core.steps += 1
        res_2153[mode] = {"first_open_t": first_open_t, "carry_open": carry_open}
        print(f"  215300 Mode={mode:16s} | first_open_t={first_open_t} | carry_open={carry_open}")

    # 5) H5: CubeEstimator re-sighting snap check when vision returns mid-release
    print("\n--- H5 CubeEstimator Re-Sighting Snap Check (220050 @ release transition) ---")
    core.reset()
    snap_rows = []
    for i in range(326):
        r = rows[i]
        q = np.array([_f(r, f"q_{jn}") for jn in JOINT_NAMES], dtype=float)
        use_vis = _i(r, "cube_visible") == 1 and _i(r, "vision_frozen") == 0
        cxy = np.array([_f(r, "cube_x"), _f(r, "cube_y")]) if use_vis else None
        cyaw = _f(r, "cube_yaw") if use_vis else None
        core.steps = i
        core.observe(q, cxy, cyaw)
        core.grip_closed_cmd = True if i >= 100 else False
    # Now simulate vision turning back on at shifted/noisy detection (cube_est + (-0.008, +0.005)) during opening
    est_before = core.estimator.xy.copy()
    core.grip_closed_cmd = False  # happens immediately when a_grip <= 0
    noisy_det = est_before + np.array([-0.008, 0.005])
    obs_resight = core.observe(q, noisy_det, 0.1)
    est_after_1 = core.estimator.xy.copy()
    print(f"  Before release: est_xy={np.round(est_before,4)} | After 1 re-sight tick (grip_closed_cmd=False): est_xy={np.round(est_after_1,4)} | jump_mm={np.linalg.norm(est_after_1 - est_before)*1000:.2f}")

    return {"mode_results": mode_results, "chatter_trace": chatter_trace, "replay_215300": res_2153}


# =============================================================================
# 3. In-Memory Prototype Adapter & Recovery for Hypothesis Benchmarking
# =============================================================================

class ProtoAdapter(RealRunnerAdapter):
    """In-memory prototype extending RealRunnerAdapter with H1/H2/H3/H4/H5 candidate mechanisms."""

    def __init__(self, core: PolicyCore, kin: ArmKinematics, q_ready: np.ndarray, rn_cfg: dict) -> None:
        self.recenter_mode = str(rn_cfg.get("proto_recenter_mode", "xy_only"))
        self.floor_aw_goal_z = float(rn_cfg.get("proto_floor_aw_goal_z_m", -1.0))
        self.open_hold_q = rn_cfg.get("proto_open_hold_q_rad", None)
        if self.open_hold_q is not None:
            self.open_hold_q = float(self.open_hold_q)
        self.open_hold_max_s = float(rn_cfg.get("proto_open_hold_max_s", 0.85))
        self.open_hold_goal_r = float(rn_cfg.get("proto_open_hold_goal_r_m", 0.035))
        self.open_hold_max_z = float(rn_cfg.get("proto_open_hold_max_z_m", 0.016))
        self.release_latch_enabled = bool(rn_cfg.get("proto_release_latch_enabled", False))
        self.release_open_thresh = float(rn_cfg.get("proto_release_open_thresh", 0.0))
        self.release_settle_s = float(rn_cfg.get("proto_release_settle_s", 0.15))
        self.release_reclose_block_s = float(rn_cfg.get("proto_release_reclose_block_s", 0.0))
        self.estimator_resight_guard = bool(rn_cfg.get("proto_estimator_resight_guard", False))
        super().__init__(core, kin, q_ready, rn_cfg)

    def reset(self) -> None:
        super().reset()
        self.open_hold_t0: Optional[float] = None
        self.open_hold_arm_q: Optional[np.ndarray] = None
        self.open_hold_done = False
        self.release_latched = False
        self.release_done_t: Optional[float] = None
        self._was_grasped_for_open = False
        self._last_grasped_offset: Optional[np.ndarray] = None
        self._last_grasped_yaw_off: float = 0.0

    def step(self, t: float, q_meas_pol: np.ndarray, cxy, cyaw):
        q_meas = np.asarray(q_meas_pol, dtype=float)
        gp = self.kin.fk(q_meas)["grasp_point"]

        cxy_eff, cyaw_eff = cxy, cyaw
        vision_frozen = False
        if (
            self.freeze_dist > 0.0
            and cxy is not None
            and self._saw_fresh_det
            and not self.core.grip_closed_cmd
            and self.core.estimator.xy is not None
        ):
            if np.linalg.norm(gp[:2] - self.core.estimator.xy) < self.freeze_dist and gp[2] < self.freeze_max_z:
                cxy_eff, cyaw_eff = None, None
                vision_frozen = True
        if cxy is not None:
            self._saw_fresh_det = True

        # H5: While jaws are actively opening around the cube during open_hold, suppress partial-jaw vision jitter
        if (
            self.estimator_resight_guard
            and self.open_hold_t0 is not None
            and not self.open_hold_done
            and float(q_meas[self.grip_idx]) < (self.open_hold_q or 0.42)
        ):
            cxy_eff, cyaw_eff = None, None

        # Track whether we were grasping before this step's action
        was_grasped_now = bool(self.core.grip_closed_cmd and float(q_meas[self.grip_idx]) > float(self.core.grasp_detect))
        if was_grasped_now or self.grasp_obs_active:
            if not self.open_hold_done:
                self._was_grasped_for_open = True
        elif not self.release_latched and self.open_hold_t0 is None:
            # Reset if we already re-opened cleanly
            self.open_hold_done = False

        remap = self._update_grasp_obs_remap(float(q_meas[self.grip_idx]))
        # H4: If release is latched, force remap/recenter off so obs doesn't snap back
        if self.release_latched:
            remap = False
            self.grasp_obs_active = False

        if not remap:
            self.grasp_roll_ref = None
        elif self.grasp_roll_ref is None:
            self.grasp_roll_ref = float(q_meas[ROLL_INDEX])
        recenter = bool(remap and self.grasp_obs_recenter_enabled)

        # Predict via proxy if remap / recenter / roll_offset
        if remap or abs(self.grasp_roll_offset) > 1e-9:
            proxy = _ProtoObsProxy(
                self.core.model,
                value=(self.grasp_obs_target if remap else None),
                recenter=recenter,
                recenter_mode=self.recenter_mode,
                goal_xy=self.core.goal_xyz[:2],
                cube_half=self.core.cube_half,
                goal_half=self.core.goal_half,
                roll_offset=self.grasp_roll_offset,
                roll_to_yaw_sign=self._roll_to_yaw_sign,
            )
            real_model, self.core.model = self.core.model, proxy
            try:
                q_target, action, info = self.core.step(q_meas, cxy_eff, cyaw_eff)
            finally:
                self.core.model = real_model
            info = {**info, "obs": proxy.obs_in}
        else:
            q_target, action, info = self.core.step(q_meas, cxy_eff, cyaw_eff)

        # H4: Release hysteresis / latch against a_grip flicker and immediate re-close
        g_now = float(q_meas[self.grip_idx])
        d_goal_est = float(np.linalg.norm(np.asarray(info["cube_est"][:2]) - self.core.goal_xyz[:2]))
        in_release_zone = (d_goal_est <= self.open_hold_goal_r) and (gp[2] <= self.open_hold_max_z)
        if self.release_latch_enabled:
            if (
                not self.release_latched
                and self._was_grasped_for_open
                and in_release_zone
                and float(action[4]) <= self.release_open_thresh
            ):
                self.release_latched = True
                self.release_done_t = None
            if self.release_latched:
                thresh_q = self.open_hold_q if self.open_hold_q is not None else 0.42
                if g_now >= thresh_q:
                    if self.release_done_t is None:
                        self.release_done_t = float(t)
                if self.release_done_t is not None and (float(t) - self.release_done_t) >= self.release_settle_s:
                    if (float(t) - self.release_done_t) >= (self.release_settle_s + self.release_reclose_block_s):
                        self.release_latched = False
                        self._was_grasped_for_open = False
                if self.release_latched:
                    if action[4] > 0.0:
                        action = action.copy()
                        action[4] = -1.0
                    q_target = q_target.copy()
                    q_target[self.grip_idx] = float(self.core.mapper.g_open)
                    self.core.grip_closed_cmd = False

        q_target, guard_meta = self._apply_approach_guard(q_target, gp)

        # Existing close_hold
        hold_close = False
        if self.close_hold_q is not None:
            should_reset = (
                action[4] <= self.close_hold_open_thresh
                if self.close_hold_t0 is not None
                else action[4] <= 0.0
            )
            if should_reset:
                self.close_hold_t0 = None
                self.close_hold_arm_q = None
                self.close_last_g = None
                self.close_stall_acc = 0.0
                self.close_hold_done = False
            else:
                if self.close_hold_t0 is None:
                    self.close_hold_t0 = float(t)
                    self.close_hold_arm_q = q_meas[:5].copy()
                    self.close_last_g = g_now
                    self.close_stall_acc = 0.0
                    self.close_hold_done = False
                else:
                    if abs(g_now - self.close_last_g) < 0.008:
                        self.close_stall_acc += self.core.dt
                    else:
                        self.close_stall_acc = 0.0
                        self.close_last_g = g_now
                elapsed = float(t) - self.close_hold_t0
                if (g_now <= self.close_hold_q or elapsed >= self.close_hold_max_s
                        or (elapsed >= 0.30 and self.close_stall_acc >= self.close_stall_s)):
                    self.close_hold_done = True
                if not self.close_hold_done:
                    q_target = q_target.copy()
                    q_target[:5] = self.close_hold_arm_q
                    hold_close = True

        # H3: Symmetric open_hold (hold arm still ONLY for genuine goal placement release)
        hold_open = False
        if self.open_hold_q is not None and not hold_close and not self.open_hold_done:
            opening_cmd = (action[4] <= self.release_open_thresh) or self.release_latched
            if not opening_cmd:
                if self.open_hold_t0 is not None and not self.release_latched:
                    self.open_hold_t0 = None
                    self.open_hold_arm_q = None
            elif self._was_grasped_for_open and (self.open_hold_t0 is not None or in_release_zone):
                if self.open_hold_t0 is None:
                    self.open_hold_t0 = float(t)
                    self.open_hold_arm_q = q_meas[:5].copy()
                elapsed_o = float(t) - self.open_hold_t0
                if g_now >= self.open_hold_q or elapsed_o >= self.open_hold_max_s:
                    self.open_hold_done = True
                    self.open_hold_t0 = None
                    self.open_hold_arm_q = None
                    if not self.release_latched:
                        self._was_grasped_for_open = False
                else:
                    q_target = q_target.copy()
                    q_target[:5] = self.open_hold_arm_q
                    q_target[self.grip_idx] = float(self.core.mapper.g_open)
                    self.core.grip_closed_cmd = False
                    hold_open = True

        hold_arm = hold_close or hold_open

        roll_lo = roll_hi = None
        roll_at_edge = 0
        if self.grasp_roll_window > 0.0 and self.grasp_roll_ref is not None:
            roll_lo = self.grasp_roll_ref - self.grasp_roll_window
            roll_hi = self.grasp_roll_ref + self.grasp_roll_window
            r_raw = float(q_target[ROLL_INDEX])
            r_clip = float(np.clip(r_raw, roll_lo, roll_hi))
            if r_clip <= roll_lo + 1e-9:
                roll_at_edge = -1
            elif r_clip >= roll_hi - 1e-9:
                roll_at_edge = +1
            if r_clip != r_raw:
                q_target = q_target.copy()
                q_target[ROLL_INDEX] = r_clip

        if hold_arm:
            self._q_target_smooth_prev = q_target[:5].copy()
        elif (0.0 < self.target_smooth_alpha < 1.0) or (self.max_arm_target_delta > 0.0):
            prev = self._q_target_smooth_prev if self._q_target_smooth_prev is not None else q_meas[:5]
            q_sm = (
                self.target_smooth_alpha * q_target[:5] + (1.0 - self.target_smooth_alpha) * prev
                if (0.0 < self.target_smooth_alpha < 1.0)
                else q_target[:5].copy()
            )
            if self.max_arm_target_delta > 0.0:
                q_sm = prev + np.clip(q_sm - prev, -self.max_arm_target_delta, self.max_arm_target_delta)
            if roll_lo is not None:
                q_sm[ROLL_INDEX] = float(np.clip(q_sm[ROLL_INDEX], roll_lo, roll_hi))
            q_target = q_target.copy()
            q_target[:5] = q_sm
            self._q_target_smooth_prev = q_sm.copy()
        else:
            self._q_target_smooth_prev = q_target[:5].copy()

        # H2: Differentiated floor anti-windup threshold when carrying near goal
        eff_floor_z = self.floor_anti_windup_z_m
        if self.floor_aw_goal_z >= 0.0 and bool(info.get("grasped_est", False)):
            d_goal = float(np.linalg.norm(np.asarray(info["cube_est"][:2]) - self.core.goal_xyz[:2]))
            if d_goal <= 0.04:
                eff_floor_z = self.floor_aw_goal_z

        if not hold_arm and self.trim_ki > 0.0 and float(np.max(self.trim_max_vec)) > 0.0 and self.q_exp_prev is not None:
            floor_block = (
                eff_floor_z > 0.0
                and gp[2] <= eff_floor_z
                and self._q_prev_meas is not None
                and float(np.max(np.abs(q_meas[:5] - self._q_prev_meas))) < 1e-3
                and self._last_a_dz < -0.1
            )
            shortfall = self.q_exp_prev - q_meas[:5]
            lowers_z = (self._gp_z_lowering_mask(q_meas, shortfall)
                        if eff_floor_z > 0.0 and gp[2] <= eff_floor_z
                        else np.zeros(5, dtype=bool))
            for idx in range(5):
                cap_i = float(self.trim_max_vec[idx])
                if cap_i <= 0.0:
                    continue
                if abs(shortfall[idx]) > self.trim_dz:
                    is_rewind = shortfall[idx] * self.q_trim[idx] < 0.0
                    if (floor_block or lowers_z[idx]) and not is_rewind:
                        continue
                    if idx == ROLL_INDEX and roll_at_edge != 0 and shortfall[idx] * roll_at_edge > 0.0:
                        continue
                    rate = self.trim_ki * (2.0 if is_rewind else 1.0)
                    self.q_trim[idx] = float(np.clip(self.q_trim[idx] + rate * shortfall[idx] * self.core.dt,
                                                     -cap_i, cap_i))

        if hold_arm:
            self.q_exp_prev = q_meas[:5].copy()
        else:
            self.q_exp_prev = q_meas[:5] + np.clip(q_target[:5] - q_meas[:5], -self.step_lim_arm, self.step_lim_arm)

        self._q_prev_meas = q_meas[:5].copy()
        self._last_a_dz = float(action[2])

        if roll_lo is not None:
            r_t = float(q_target[ROLL_INDEX])
            self.q_trim[ROLL_INDEX] = float(np.clip(self.q_trim[ROLL_INDEX], roll_lo - r_t, roll_hi - r_t))
        q_cmd = q_target.copy()
        q_cmd[:5] += self.q_trim[:5]
        if hold_arm:
            guard_meta["approach_guard"] = False
        g_floor = float(q_meas[self.grip_idx]) + self.grip_off - self.grasp_hold_squeeze
        hold_clamp = bool(self.grasp_obs_active and float(q_cmd[self.grip_idx]) + self.grip_off < g_floor)
        meta = {
            "vision_frozen": vision_frozen,
            "hold_close": hold_close,
            "hold_open": hold_open,
            "q_trim": self.q_trim.copy(),
            "grasp_obs_remap": bool(remap),
            "grasp_hold_clamp": hold_clamp,
            "grasp_obs_recenter": recenter,
            "grasp_roll_clamp": roll_lo is not None,
            **guard_meta,
        }
        return q_cmd, q_target, action, info, meta


class _ProtoObsProxy(_ObsGripRemapModel):
    """Extends _ObsGripRemapModel with consistent recenter modes for H1."""

    def __init__(
        self,
        model,
        value: float | None = None,
        recenter: bool = False,
        recenter_mode: str = "xy_only",
        goal_xy: np.ndarray | None = None,
        cube_half: float = 0.0125,
        goal_half: float = 0.025,
        roll_offset: float = 0.0,
        roll_to_yaw_sign: float = 1.0,
    ) -> None:
        super().__init__(
            model, value=value, recenter=recenter,
            roll_offset=roll_offset, roll_to_yaw_sign=roll_to_yaw_sign,
        )
        self.recenter_mode = recenter_mode
        self.goal_xy = goal_xy if goal_xy is not None else GOAL_XY
        self.cube_half = float(cube_half)
        self.goal_half = float(goal_half)

    def predict(self, obs, deterministic: bool = True):
        o = np.array(obs, copy=True)
        if self.value is not None:
            o[GRIPPER_INDEX] = self.value
        if self.recenter:
            if self.recenter_mode == "xy_only":
                o[OBS_CUBE_REL_XY] = 0.0
            elif self.recenter_mode == "consistent_cube":
                o[OBS_CUBE_REL_XY] = 0.0
                o[22:24] = o[19:21]
            elif self.recenter_mode == "consistent_gp":
                gp_xy = o[6:8].copy()
                o[11:13] = gp_xy
                o[OBS_CUBE_REL_XY] = 0.0
                o[19:21] = self.goal_xy - gp_xy
                # Note: goal_margin (30,31) uses cube_yaw from sin4/cos4 via fold_quarter proxy
                # sin4t, cos4t -> 4*th
                th4 = math.atan2(float(o[14]), float(o[15]))
                th = th4 / 4.0
                ext = self.cube_half * (abs(math.cos(th)) + abs(math.sin(th)))
                dx = abs(float(gp_xy[0]) - float(self.goal_xy[0])) + ext
                dy = abs(float(gp_xy[1]) - float(self.goal_xy[1])) + ext
                m = float(self.goal_half - max(dx, dy))
                if len(o) > 31:
                    o[30] = float(np.clip(m / self.goal_half, -2.0, 1.0))
                    o[31] = float(m >= 0.001)
        if abs(self.roll_offset) > 1e-9:
            o[ROLL_INDEX] = float(o[ROLL_INDEX]) - self.roll_offset
            delta = -2.0 * self.roll_to_yaw_sign * self.roll_offset
            s2, c2 = float(o[9]), float(o[10])
            cd, sd = math.cos(delta), math.sin(delta)
            o[9] = s2 * cd + c2 * sd
            o[10] = c2 * cd - s2 * sd
        self.obs_in = o
        return self.model.predict(o, deterministic=deterministic)


class ProtoRecovery(RecoveryWrapper):
    """Guard RecoveryWrapper against false arm_stall during hold_open."""

    def _detect_trigger(self, t, q_meas, q_cmd, action, info, meta):
        if bool(meta.get("hold_open", False)):
            meta_mod = {**meta, "hold_close": True}
            return super()._detect_trigger(t, q_meas, q_cmd, action, info, meta_mod)
        return super()._detect_trigger(t, q_meas, q_cmd, action, info, meta)


_BUNDLE_CACHE: dict[str, Any] = {}


def _get_run_bundle():
    if "bundle" not in _BUNDLE_CACHE:
        _BUNDLE_CACHE["bundle"] = load_run_bundle("A_sym_v8", which="best")
    return _BUNDLE_CACHE["bundle"]


def run_proto_episode(
    faults: dict[str, Any],
    rn_overrides: dict[str, Any],
    seed: int,
    use_recovery: bool = True,
    use_proto: bool = True,
    trace_post_grasp: bool = False,
) -> dict[str, Any]:
    """Run one sim_faults episode using either baseline RealRunnerAdapter or ProtoAdapter."""
    cfg, model = _get_run_bundle()
    f_dict = copy.deepcopy(PRESETS["ideal"])
    f_dict.update(faults)
    servo, gripper, camera = build_fault_components(f_dict)
    rn_cfg = build_adapter_cfg(f_dict, None)
    rn_cfg.update(rn_overrides)

    robot = RealisticSimRobot(config=cfg, servo=servo, gripper=gripper, camera=camera)
    robot.reset(seed=seed)

    q_ready = runner_ready_pose(cfg, robot.kin, rn_cfg)
    if abs(float(rn_cfg.get("grasp_roll_offset_rad", 0.0) or 0.0)) > 1e-9:
        robot.data.qpos[robot.kin.qadr] = q_ready
        robot.data.qvel[robot.kin.dadr] = 0.0
        robot.cmd = q_ready.copy()
        robot.data.ctrl[robot.act] = q_ready
        mujoco.mj_forward(robot.model, robot.data)
        robot.servo.reset(robot.cmd)
        robot._q_hist.clear()
        robot._q_hist.append(robot.joint_q().copy())

    core = PolicyCore(cfg, robot.kin, model)
    adapter = ProtoAdapter(core, robot.kin, q_ready, rn_cfg) if use_proto else RealRunnerAdapter(core, robot.kin, q_ready, rn_cfg)
    if use_recovery:
        runner_obj: Any = ProtoRecovery(adapter, rn_cfg) if use_proto else RecoveryWrapper(adapter, rn_cfg)
    else:
        runner_obj = adapter
    runner_obj.reset()

    rng = np.random.default_rng(int(seed) + 10007)

    tgt_hist: list[np.ndarray] = []
    ever_grasped = False
    ever_lifted = False
    ever_placed = False
    ever_released = False
    max_dtgt_carry_place = 0.0
    grip_flickers_at_goal = 0
    prev_grip_sign_goal: Optional[bool] = None
    release_start_cube_xy: Optional[np.ndarray] = None
    release_slide_mm = 0.0
    max_abs_roll = 0.0
    recovery_count = 0
    pg_trace = []

    info: dict[str, Any] = robot._info(False, False, "running")
    try:
        for _ in range(robot.max_steps):
            t = float(robot.data.time)
            q_before = robot.joint_measure()
            q_raw_in = q_before.copy()
            q_raw_in[GRIPPER_INDEX] += adapter.grip_off
            q_pol_in = adapter.raw_to_policy_q(q_raw_in)

            gp = robot.kin.fk(q_pol_in)["grasp_point"]
            cxy, cyaw = camera.measure(robot.cube_pos()[:2], robot.cube_yaw(), gp, rng=rng)

            q_cmd_pol, q_target_pol, action, step_info, meta = runner_obj.step(t, q_pol_in, cxy, cyaw)
            if use_recovery:
                recovery_count = max(recovery_count, int(meta.get("recovery_count", 0)))
            q_cmd_raw = adapter.policy_to_raw_q(q_cmd_pol, q_meas_pol=q_pol_in)

            max_abs_roll = max(max_abs_roll, abs(float(q_pol_in[ROLL_INDEX])))
            if tgt_hist and ever_grasped and meta.get("recovery_state", "POLICY") == "POLICY":
                dtgt = float(np.max(np.abs(q_target_pol[:5] - tgt_hist[-1])))
                if dtgt > max_dtgt_carry_place:
                    max_dtgt_carry_place = dtgt
            tgt_hist.append(q_target_pol[:5].copy())

            closed_cmd = bool(action[4] > 0.0)
            _, _, term, trunc, info = robot.step_q(
                q_cmd_raw,
                grip_closed_cmd=closed_cmd,
                action_for_log=action,
                is_raw=True,
                adapter_grip_offset=adapter.grip_off,
            )

            ms = int(info["max_stage"])
            ever_grasped |= ms >= 1
            ever_lifted |= ms >= 2
            ever_placed |= ms >= 3
            ever_released |= ms >= 4

            cpos = np.asarray(info["cube_pos"], dtype=float)
            d_goal = float(np.linalg.norm(cpos[:2] - GOAL_XY))
            if ms >= 2 and d_goal < 0.035:
                if prev_grip_sign_goal is not None and closed_cmd != prev_grip_sign_goal:
                    grip_flickers_at_goal += 1
                prev_grip_sign_goal = closed_cmd

            if ms == 3 and release_start_cube_xy is None and not closed_cmd:
                release_start_cube_xy = cpos[:2].copy()
            if release_start_cube_xy is not None and ms in (3, 4):
                sl = float(np.linalg.norm(cpos[:2] - release_start_cube_xy) * 1000.0)
                if sl > release_slide_mm:
                    release_slide_mm = sl

            if trace_post_grasp and ever_grasped and (
                len(pg_trace) == 0
                or meta.get("hold_open", False)
                or (not closed_cmd and d_goal < 0.05)
                or int(info["drops"]) > 0
                or int(info["steps"]) % 20 == 0
                or term or trunc
            ):
                pg_trace.append(
                    f"t={t:5.2f} stg={ms} dG={d_goal*1000:4.1f}mm cz={cpos[2]*1000:4.1f} gpz={gp[2]*1000:4.1f} "
                    f"g={q_pol_in[GRIPPER_INDEX]:+.3f} ag={action[4]:+.2f} dz={action[2]:+.2f} "
                    f"ho={int(meta.get('hold_open', False))} rm={int(meta.get('grasp_obs_remap', False))} "
                    f"drp={int(info['drops'])}"
                )

            if term or trunc:
                break
    finally:
        robot.close()

    res = {
        "seed": seed,
        "success": bool(info["is_success"]),
        "end_reason": str(info["end_reason"]),
        "max_stage": int(info["max_stage"]),
        "drops": int(info["drops"]),
        "sim_time_s": round(float(info["sim_time"]), 2),
        "final_margin_mm": round(float(info.get("goal_margin_m", 0.0)) * 1000.0, 2),
        "release_slide_mm": round(release_slide_mm, 2),
        "grip_flickers_goal": grip_flickers_at_goal,
        "max_dtgt_carry_rad": round(max_dtgt_carry_place, 4),
        "max_abs_roll": round(max_abs_roll, 3),
        "recovery_count": recovery_count,
    }
    if trace_post_grasp:
        res["pg_trace"] = pg_trace
    return res


def _worker_task(task: tuple) -> tuple[str, dict[str, Any]]:
    label, faults, rn_ov, seed, use_rec, use_proto = task
    res = run_proto_episode(faults, rn_ov, seed, use_recovery=use_rec, use_proto=use_proto)
    return label, res


def build_benchmark_configs() -> list[tuple[str, dict[str, Any], dict[str, Any], bool, bool]]:
    """Build baseline + ablation configs across fault suites (focused Phase A suite)."""
    ideal_plan_a = {**PRESETS["ideal"], "name": "ideal_realcfg", "plan_a": True}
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
    day1_plan_a = {**PRESETS["day1_planA"], "bias_max_m": None}
    day2_remap_active = {
        **joint_db_day2,
        "name": "day2_remap_active",
    }

    variants = [
        ("baseline_realcfg", {}, False),
        ("H2_floor_aw_goal007", {"proto_floor_aw_goal_z_m": 0.007}, True),
        ("H34_z016_oh040_latch", {"proto_open_hold_q_rad": 0.40, "proto_open_hold_max_s": 0.85, "proto_open_hold_max_z_m": 0.016, "proto_release_open_thresh": -0.15, "proto_release_latch_enabled": True, "proto_release_settle_s": 0.15}, True),
        ("H2345_z016_combo", {"proto_floor_aw_goal_z_m": 0.007, "proto_open_hold_q_rad": 0.40, "proto_open_hold_max_s": 0.85, "proto_open_hold_max_z_m": 0.016, "proto_release_open_thresh": -0.15, "proto_release_latch_enabled": True, "proto_release_settle_s": 0.15, "proto_estimator_resight_guard": True}, True),
    ]

    sag_variants = [
        ("baseline_remap_xy", {"grasp_obs_remap_min_q_rad": -0.05}, False),
        ("H1_recenter_off", {"grasp_obs_remap_min_q_rad": -0.05, "grasp_obs_recenter_enabled": False}, True),
        ("H1_recenter_cons_cube", {"grasp_obs_remap_min_q_rad": -0.05, "proto_recenter_mode": "consistent_cube"}, True),
        ("H1_recenter_cons_gp", {"grasp_obs_remap_min_q_rad": -0.05, "proto_recenter_mode": "consistent_gp"}, True),
        ("H5_roll_win_off", {"grasp_obs_remap_min_q_rad": -0.05, "grasp_roll_window_rad": 0.0}, True),
        ("H2345_z016_combo", {"grasp_obs_remap_min_q_rad": -0.05, "proto_floor_aw_goal_z_m": 0.007, "proto_open_hold_q_rad": 0.40, "proto_open_hold_max_s": 0.85, "proto_open_hold_max_z_m": 0.016, "proto_release_open_thresh": -0.15, "proto_release_latch_enabled": True, "proto_release_settle_s": 0.15, "proto_estimator_resight_guard": True}, True),
    ]

    suites = [
        ("ideal", ideal_plan_a, 0.0, variants),
        ("joint_db_day2", joint_db_day2, 0.0, variants),
        ("day1_planA", day1_plan_a, 0.0, variants),
        ("day2_+90deg", joint_db_day2, 1.5708, variants),
        ("day2_-90deg", joint_db_day2, -1.5708, variants),
        ("day2_remap_active", day2_remap_active, 0.0, sag_variants),
    ]

    configs = []
    for s_name, f_dict, roll_off, v_list in suites:
        for v_name, ov, use_proto in v_list:
            ov_full = dict(ov)
            if abs(roll_off) > 1e-9:
                ov_full["grasp_roll_offset_rad"] = roll_off
            configs.append((f"{s_name}|{v_name}", f_dict, ov_full, True, use_proto))
    return configs


def run_benchmark(workers: int = 4, seeds: Sequence[int] = tuple(range(10))) -> dict[str, Any]:
    workers = min(max(1, int(workers)), 4)  # Enforce CPU budget <= 4
    configs = build_benchmark_configs()
    tasks = []
    for label, f_dict, ov, use_rec, use_proto in configs:
        for seed in seeds:
            tasks.append((label, f_dict, ov, int(seed), use_rec, use_proto))

    print(f"\n=== Running {len(tasks)} sim_faults rollouts across {len(configs)} configs (workers={workers}) ===")
    grouped: dict[str, list[dict[str, Any]]] = {c[0]: [] for c in configs}
    ctx = multiprocessing.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
        for label, res in ex.map(_worker_task, tasks, chunksize=2):
            grouped[label].append(res)

    summary = {}
    print(f"\n{'Suite|Variant':40s} | {'Succ':>5s} | {'Lift':>4s} | {'Plc':>3s} | {'Rel':>3s} | {'Drop':>4s} | {'Time':>5s} | {'Slide':>5s} | {'Flk':>4s} | {'dTgt':>6s} | Failure Breakdown")
    print("-" * 120)
    for label, _, _, _, _ in configs:
        rows = sorted(grouped[label], key=lambda x: x["seed"])
        n = len(rows)
        succ = sum(r["success"] for r in rows)
        lift = sum(r["max_stage"] >= 2 for r in rows)
        plc = sum(r["max_stage"] >= 3 for r in rows)
        rel = sum(r["max_stage"] >= 4 for r in rows)
        drops = sum(r["drops"] for r in rows)
        succ_times = [r["sim_time_s"] for r in rows if r["success"]]
        mean_t = float(np.mean(succ_times)) if succ_times else float("nan")
        mean_slide = float(np.mean([r["release_slide_mm"] for r in rows if r["max_stage"] >= 3] or [0.0]))
        mean_flk = float(np.mean([r["grip_flickers_goal"] for r in rows]))
        max_dtgt = float(np.max([r["max_dtgt_carry_rad"] for r in rows]))
        reasons: dict[str, int] = {}
        for r in rows:
            if not r["success"]:
                reasons[r["end_reason"]] = reasons.get(r["end_reason"], 0) + 1
        summary[label] = {
            "n": n,
            "success": succ,
            "lifted": lift,
            "placed": plc,
            "released": rel,
            "drops": drops,
            "mean_time_s": round(mean_t, 2) if not math.isnan(mean_t) else None,
            "mean_slide_mm": round(mean_slide, 2),
            "mean_flickers_goal": round(mean_flk, 2),
            "max_dtgt_carry_rad": round(max_dtgt, 4),
            "failures": reasons,
            "episodes": rows,
        }
        t_str = f"{mean_t:5.2f}" if not math.isnan(mean_t) else "  n/a"
        print(
            f"{label:40s} | {succ:2d}/{n:2d} | {lift:4d} | {plc:3d} | {rel:3d} | {drops:4d} | {t_str} | "
            f"{mean_slide:5.2f} | {mean_flk:4.2f} | {max_dtgt:6.4f} | {reasons}"
        )
    return summary


def trace_failures_diagnostic() -> None:
    """Inspect why baseline vs H3/H4 failed on specific seeds across suites."""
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
    day1_plan_a = {**PRESETS["day1_planA"], "bias_max_m": None}
    cases = [
        ("ideal", {**PRESETS["ideal"], "plan_a": True}, {}, 6),
        ("joint_db_day2", joint_db_day2, {}, 0),
        ("joint_db_day2", joint_db_day2, {}, 8),
        ("day1_planA", day1_plan_a, {}, 0),
        ("day2_-90deg", joint_db_day2, {"grasp_roll_offset_rad": -1.5708}, 5),
        ("day2_-90deg", joint_db_day2, {"grasp_roll_offset_rad": -1.5708}, 7),
    ]
    print("\n=== Failure Seed Diff Trace (baseline vs H3_open_hold_040) ===")
    for s_name, f_dict, base_ov, seed in cases:
        r_base = run_proto_episode(f_dict, base_ov, seed, use_recovery=True, use_proto=False, trace_post_grasp=True)
        r_h3 = run_proto_episode(
            f_dict,
            {**base_ov, "proto_open_hold_q_rad": 0.40, "proto_open_hold_max_s": 0.9},
            seed, use_recovery=True, use_proto=True, trace_post_grasp=True,
        )
        print(
            f"\n[{s_name} seed={seed}] BASE={r_base['success']}({r_base['end_reason']},slide={r_base['release_slide_mm']}) "
            f"vs H3={r_h3['success']}({r_h3['end_reason']},slide={r_h3['release_slide_mm']},dtgt={r_h3['max_dtgt_carry_rad']})",
            flush=True,
        )
        ho_lines = [l for l in r_h3["pg_trace"] if "ho=1" in l]
        print("  H3 ho=1 count:", len(ho_lines), "first 6 ho=1:", ho_lines[:6], flush=True)
        print("  H3 first 10 pg:", r_h3["pg_trace"][:10], flush=True)
        print("  BASE first 10 pg:", r_base["pg_trace"][:10], flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Analyze post-grasp carry, place, and release failures (Phase A)")
    ap.add_argument("--logs", action="store_true", help="Scan real 20261207_*.csv logs and timelines")
    ap.add_argument("--replay", action="store_true", help="Run counterfactual replay on 220050/215300")
    ap.add_argument("--trace", action="store_true", help="Trace baseline vs H3 seed diffs")
    ap.add_argument("--bench", action="store_true", help="Run sim_faults prototype benchmark")
    ap.add_argument("--all", action="store_true", help="Run logs + replay + bench")
    ap.add_argument("--workers", type=int, default=4, help="Parallel workers (capped at 4)")
    ap.add_argument("--out-json", default=None, help="Optional path to dump JSON results")
    args = ap.parse_args()

    if not (args.logs or args.replay or args.trace or args.bench or args.all):
        args.all = True

    out: dict[str, Any] = {}
    if args.logs or args.all:
        out["logs"] = run_log_scan()
    if args.replay or args.all:
        out["replay"] = run_counterfactual_replay()
    if args.trace:
        trace_failures_diagnostic()
    if args.bench or args.all:
        out["bench"] = run_benchmark(workers=args.workers)

    if args.out_json:
        p = Path(args.out_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
