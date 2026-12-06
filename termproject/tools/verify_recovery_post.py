"""I8: 수정 후 정책 반응 및 복구 로직 폐루프 재검증 (A7 Before/After 비교).

실행 예시:
  python -m tools.verify_recovery_post --quick
  python -m tools.verify_recovery_post --workers 4 --out reports/policy_probe_post
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pickplace.controller import PolicyCore, ready_pose  # noqa: E402
from pickplace.geometry import fold_quarter  # noqa: E402
from pickplace.kinematics import GRIPPER_INDEX  # noqa: E402
from real.recovery import RecoveryWrapper  # noqa: E402
from tools.policy_probe import (  # noqa: E402
    DEFAULT_EST_XY,
    DEFAULT_INJECT_GP,
    START_DAY1,
    build_p1_initial_state,
    make_p1_camera,
)
from tools.sim_faults import (  # noqa: E402
    PRESETS,
    GripperModel,
    RealisticSimRobot,
    ServoModel,
    _import_real_adapter,
    build_adapter_cfg,
    build_fault_components,
    load_run_bundle,
)

JOINT_DB_A5 = [0.005, 0.005, 0.04, 0.015, 0.04, 0.005]

# A7(수정 전) 기준치: agent/test/results/A7.md 및 reports/policy_probe/summary_tables.md 기준
A7_BASELINE: dict[str, Any] = {
    "e1_p1b_planA_off": {
        "n": 20, "success_count": 0, "success_rate": 0.000,
        "push10": "0/10", "push20": "0/10",
        "end_reasons": {"outside_goal": 10, "grasp_fail": 8, "timeout_not_released": 1, "timeout_carrying": 1},
    },
    "e1_p1b_planA_on_proto": {
        "n": 20, "success_count": 9, "success_rate": 0.450,
        "push10": "8/10", "push20": "1/10",
        "triggered_seeds": 19, "mean_recovery_count": 1.10,
        "end_reasons": {"success": 9, "grasp_fail": 6, "outside_goal": 2, "lift_fail": 2, "timeout_carrying": 1},
    },
    "e2_db04_off": {
        "n": 20, "success_count": 9, "success_rate": 0.450,
        "mean_retry_count": 0.000, "mean_recovery_count": 0.000,
        "dropped": 1, "mean_max_stall_s": 1.943, "mean_cube_push_mm": None,
        "end_reasons": {"success": 9, "timeout_carrying": 8, "timeout_not_released": 2, "dropped": 1},
    },
    "e2_db04_on_spec": {
        "n": 20, "success_count": 7, "success_rate": 0.350,
        "triggered_seeds": 19, "mean_recovery_count": 1.45,
        "dropped": 8, "mean_max_stall_s": 0.99,
        "end_reasons": {"success": 7, "dropped": 8, "timeout_carrying": 3, "grasp_fail": 1, "outside_goal": 1},
    },
    "e2_db04_on_tuned": {
        "n": 20, "success_count": 8, "success_rate": 0.400,
        "triggered_seeds": 3, "mean_recovery_count": 0.15,
        "dropped": 3, "mean_max_stall_s": 1.88,
        "end_reasons": {"success": 8, "timeout_carrying": 7, "dropped": 3, "timeout_not_released": 2},
    },
    "e2_db015_off": {
        "n": 20, "success_count": 17, "success_rate": 0.850,
        "mean_retry_count": 0.150, "mean_recovery_count": 0.000,
        "dropped": 2, "mean_max_stall_s": 1.667,
        "end_reasons": {"success": 17, "dropped": 2, "outside_goal": 1},
    },
    "e2_db015_on_tuned": {
        "n": 20, "success_count": 18, "success_rate": 0.900,
        "triggered_seeds": 4, "mean_recovery_count": 0.25,
        "dropped": 2, "mean_max_stall_s": 1.02,
        "end_reasons": {"success": 18, "dropped": 2},
    },
    "e2_joint_db_off": {
        "n": 20, "success_count": 2, "success_rate": 0.100,
        "mean_retry_count": 0.000, "mean_recovery_count": 0.000,
        "dropped": 5, "mean_max_stall_s": 2.090,
        "end_reasons": {"timeout_carrying": 9, "dropped": 5, "timeout_not_released": 3, "success": 2, "outside_goal": 1},
    },
}


def _track_trigger_step(
    runner: RecoveryWrapper,
    t: float,
    q_pol_in: np.ndarray,
    q_cmd_pol: np.ndarray,
    step_info: dict[str, Any],
    meta: dict[str, Any],
    *,
    prev_state: str,
    prev_rc: int,
    prev_stage: int,
    q_prev_meas: np.ndarray | None,
    gp: np.ndarray,
    trigger_events: list[dict[str, Any]],
    guard_stats: dict[str, int],
) -> None:
    """RecoveryWrapper 의 발동·release_hold_guard 억제를 비침습으로 계측한다."""
    if not runner.recovery_enabled:
        return

    if prev_state == "POLICY":
        arm_req = float(np.max(np.abs(q_cmd_pol[:5] - q_pol_in[:5])))
        arm_stalled = (
            q_prev_meas is not None
            and float(np.max(np.abs(q_pol_in[:5] - q_prev_meas))) < 0.001
        )
        release_guard_active = (
            runner._release_t is not None
            and (float(t) - runner._release_t) <= (runner.release_hold_guard_s + 1e-9)
            and float(q_pol_in[GRIPPER_INDEX]) > 0.35
        )
        if release_guard_active:
            guard_stats["active_steps"] += 1
            grasped_now = bool(runner._prev_grasped)
            if (not bool(meta.get("hold_close", False))) and (not grasped_now) and arm_req > 0.005 and arm_stalled:
                guard_stats["blocked_stall_steps"] += 1

    rc = int(meta.get("recovery_count", 0))
    trig = meta.get("recovery_trigger")
    if rc > prev_rc and trig is not None:
        trigger_events.append({
            "retry_idx": rc,
            "t": round(float(t), 3),
            "reason": str(trig),
            "stage": int(prev_stage),
            "grasped_est": bool(runner._prev_grasped),
            "q_gripper": round(float(q_pol_in[GRIPPER_INDEX]), 4),
            "gp_z": round(float(gp[2]), 4),
        })


def run_e1_episode(
    push_mm: float,
    seed: int,
    use_recovery: bool,
    *,
    run: str = "A_sym_v8",
    remaining_s: float = 22.0,
) -> dict[str, Any]:
    """E1: P1(b)+PlanA 빈 닫힘 직후 주입 상태를 수정된 real.yaml + RealRunnerAdapter + RecoveryWrapper 로 실행."""
    RealRunnerAdapter = _import_real_adapter()
    cfg, model = load_run_bundle(run, which="best")

    servo = ServoModel(deadband_rad=0.0)
    gripper = GripperModel(close_time_s=None, offset_rad=0.0)
    camera = make_p1_camera("a4_occlusion")

    robot = RealisticSimRobot(config=cfg, servo=servo, gripper=gripper, camera=camera)
    robot.reset(seed=seed, options={"cube_xy": [0.303 + float(push_mm) / 1000.0, 0.0], "cube_yaw": 0.05})
    build_p1_initial_state(
        cfg, robot, push_mm=push_mm, cube_yaw=0.05, target_gp=DEFAULT_INJECT_GP, remaining_s=remaining_s
    )

    q_ready = ready_pose(cfg, robot.kin)
    core = PolicyCore(cfg, robot.kin, model)
    rn_cfg = build_adapter_cfg({"plan_a": True}, {"recovery_enabled": bool(use_recovery)})
    adapter = RealRunnerAdapter(core, robot.kin, q_ready, rn_cfg)
    runner = RecoveryWrapper(adapter, rn_cfg)
    runner.reset()

    elapsed_steps = int(round((float(cfg["task"]["time_limit_s"]) - float(remaining_s)) / core.dt))
    core.steps = elapsed_steps
    core.grip_closed_cmd = True
    core.estimator.xy = DEFAULT_EST_XY.copy()
    core.estimator.yaw = float(fold_quarter(0.05))
    core.estimator._grasp_offset = None
    core.estimator.visible = False

    rng = np.random.default_rng(int(seed) + 10007)
    n_limit = robot.max_steps - robot.steps

    start_xy = robot.cube_pos()[:2].copy()
    cube_push_mm = 0.0
    ever_grasped = False
    opened_gripper = False
    first_open_t: float | None = None
    reclose_attempts = 0
    retry_grasped = False
    prev_closed_cmd = True
    visible_count = 0
    total_steps = 0
    stall_time_s = 0.0
    cur_stall_s = 0.0
    max_stall_s = 0.0

    trigger_events: list[dict[str, Any]] = []
    guard_stats = {"active_steps": 0, "blocked_stall_steps": 0}
    info: dict[str, Any] = robot._info(False, False, "running")

    try:
        for _ in range(n_limit):
            t = float(robot.data.time)
            q_before = robot.joint_measure()
            q_raw_in = q_before.copy()
            q_raw_in[GRIPPER_INDEX] += adapter.grip_off
            q_pol_in = adapter.raw_to_policy_q(q_raw_in)

            gp = robot.kin.fk(q_pol_in)["grasp_point"]
            cxy, cyaw = camera.measure(robot.cube_pos()[:2], robot.cube_yaw(), gp, rng=rng)
            if cxy is not None:
                visible_count += 1

            prev_state = runner.state
            prev_rc = runner.recovery_count
            prev_stage = int(info.get("stage", 0))
            q_prev_meas = None if runner._q_prev is None else runner._q_prev.copy()

            q_cmd_pol, _, action, step_info, meta = runner.step(t, q_pol_in, cxy, cyaw)
            _track_trigger_step(
                runner, t, q_pol_in, q_cmd_pol, step_info, meta,
                prev_state=prev_state, prev_rc=prev_rc, prev_stage=prev_stage,
                q_prev_meas=q_prev_meas, gp=gp,
                trigger_events=trigger_events, guard_stats=guard_stats,
            )

            q_cmd_raw = adapter.policy_to_raw_q(q_cmd_pol, q_meas_pol=q_pol_in)
            closed_cmd = bool(action[4] > 0.0)
            if not closed_cmd and not opened_gripper:
                opened_gripper = True
                first_open_t = t
            if closed_cmd and not prev_closed_cmd and opened_gripper:
                reclose_attempts += 1

            _, _, term, trunc, info = robot.step_q(
                q_cmd_raw,
                grip_closed_cmd=closed_cmd,
                action_for_log=action,
                is_raw=True,
                adapter_grip_offset=adapter.grip_off,
            )
            total_steps += 1
            q_after = robot.joint_measure()

            both_contact = bool(info.get("both_fingers_contact", False))
            if both_contact:
                ever_grasped = True
            if opened_gripper and both_contact:
                retry_grasped = True
            if not ever_grasped:
                disp_mm = float(np.linalg.norm(robot.cube_pos()[:2] - start_xy) * 1000.0)
                if disp_mm > cube_push_mm:
                    cube_push_mm = disp_mm

            arm_req = float(np.max(np.abs(q_cmd_pol[:5] - q_pol_in[:5])))
            arm_moved = float(np.max(np.abs(q_after[:5] - q_before[:5])))
            if arm_req > 0.005 and arm_moved < 1e-3:
                stall_time_s += robot.dt
                cur_stall_s += robot.dt
                if cur_stall_s > max_stall_s:
                    max_stall_s = cur_stall_s
            else:
                cur_stall_s = 0.0

            prev_closed_cmd = closed_cmd
            if term or trunc:
                break
    finally:
        robot.close()

    success = bool(info["is_success"])
    return {
        "experiment": "E1",
        "use_recovery": bool(use_recovery),
        "push_mm": int(push_mm),
        "seed": int(seed),
        "camera_bias_max_m": float(camera.bias_max_m),
        "success": success,
        "end_reason": str(info["end_reason"]),
        "opened_gripper": opened_gripper,
        "first_open_t": round(first_open_t, 3) if first_open_t is not None else None,
        "reclose_attempts": int(reclose_attempts),
        "retry_grasped": bool(retry_grasped),
        "recovery_count": int(runner.recovery_count),
        "recovery_triggers": [e["reason"] for e in trigger_events],
        "trigger_events": trigger_events,
        "guard_stats": guard_stats,
        "cube_push_mm": round(cube_push_mm, 2),
        "stall_time_s": round(stall_time_s, 3),
        "max_stall_s": round(max_stall_s, 3),
        "visible_fraction": round(visible_count / max(total_steps, 1), 4),
        "time_to_success_s": round(float(info["sim_time"]), 3) if success else None,
        "max_stage": int(info["max_stage"]),
        "drops": int(info["drops"]),
        "sim_time_s": round(float(info["sim_time"]), 3),
    }


def run_e2_episode(
    db_name: str,
    deadband_rad: float | Sequence[float],
    seed: int,
    use_recovery: bool,
    *,
    run: str = "A_sym_v8",
    start: Sequence[float] = START_DAY1,
) -> dict[str, Any]:
    """E2: day1_planA 폐루프(bias_max_m=0.0101) 실행 및 E3 트리거/오탐 계측."""
    RealRunnerAdapter = _import_real_adapter()
    cfg, model = load_run_bundle(run, which="best")

    f_dict = copy.deepcopy(PRESETS["ideal"])
    f_dict.update(PRESETS["day1_planA"])
    f_dict["deadband_rad"] = deadband_rad

    servo, gripper, camera = build_fault_components(f_dict)
    if abs(float(camera.bias_max_m) - 0.0101) > 1e-6:
        raise AssertionError(f"Expected CameraModel.bias_max_m == 0.0101, got {camera.bias_max_m}")
    rn_cfg = build_adapter_cfg(f_dict, {"recovery_enabled": bool(use_recovery)})

    robot = RealisticSimRobot(config=cfg, servo=servo, gripper=gripper, camera=camera)
    sx, sy = float(start[0]), float(start[1])
    syaw = float(start[2]) if len(start) >= 3 else 0.0
    robot.reset(seed=seed, options={"cube_xy": [sx, sy], "cube_yaw": syaw})

    q_ready = ready_pose(cfg, robot.kin)
    core = PolicyCore(cfg, robot.kin, model)
    adapter = RealRunnerAdapter(core, robot.kin, q_ready, rn_cfg)
    runner = RecoveryWrapper(adapter, rn_cfg)
    runner.reset()

    rng = np.random.default_rng(int(seed) + 10007)
    n_limit = robot.max_steps
    grasp_detect = float(cfg["robot"]["grasp_detect_rad"])

    start_xy = robot.cube_pos()[:2].copy()
    cube_push_mm = 0.0
    ever_grasped = False
    visible_count = 0
    total_steps = 0

    first_close_t: float | None = None
    first_grasp_success = False
    n_close_attempts = 0
    prev_closed_cmd = False
    attempt_active = False
    attempt_grasped = False
    pending_empty_retry = False
    retry_count = 0

    stall_time_s = 0.0
    cur_stall_s = 0.0
    max_stall_s = 0.0

    trigger_events: list[dict[str, Any]] = []
    guard_stats = {"active_steps": 0, "blocked_stall_steps": 0}
    info: dict[str, Any] = robot._info(False, False, "running")

    try:
        for _ in range(n_limit):
            t = float(robot.data.time)
            q_before = robot.joint_measure()
            q_raw_in = q_before.copy()
            q_raw_in[GRIPPER_INDEX] += adapter.grip_off
            q_pol_in = adapter.raw_to_policy_q(q_raw_in)

            gp = robot.kin.fk(q_pol_in)["grasp_point"]
            cxy, cyaw = camera.measure(robot.cube_pos()[:2], robot.cube_yaw(), gp, rng=rng)
            if cxy is not None:
                visible_count += 1

            prev_state = runner.state
            prev_rc = runner.recovery_count
            prev_stage = int(info.get("stage", 0))
            q_prev_meas = None if runner._q_prev is None else runner._q_prev.copy()

            q_cmd_pol, _, action, step_info, meta = runner.step(t, q_pol_in, cxy, cyaw)
            _track_trigger_step(
                runner, t, q_pol_in, q_cmd_pol, step_info, meta,
                prev_state=prev_state, prev_rc=prev_rc, prev_stage=prev_stage,
                q_prev_meas=q_prev_meas, gp=gp,
                trigger_events=trigger_events, guard_stats=guard_stats,
            )

            q_cmd_raw = adapter.policy_to_raw_q(q_cmd_pol, q_meas_pol=q_pol_in)
            closed_cmd = bool(action[4] > 0.0)
            if closed_cmd and not prev_closed_cmd:
                n_close_attempts += 1
                attempt_active = True
                attempt_grasped = False
                if first_close_t is None:
                    first_close_t = t
                if pending_empty_retry:
                    retry_count += 1
                    pending_empty_retry = False

            _, _, term, trunc, info = robot.step_q(
                q_cmd_raw,
                grip_closed_cmd=closed_cmd,
                action_for_log=action,
                is_raw=True,
                adapter_grip_offset=adapter.grip_off,
            )
            total_steps += 1
            q_after = robot.joint_measure()

            both_contact = bool(info.get("both_fingers_contact", False))
            if both_contact:
                ever_grasped = True
                attempt_grasped = True
                if n_close_attempts == 1:
                    first_grasp_success = True
            if not ever_grasped:
                disp_mm = float(np.linalg.norm(robot.cube_pos()[:2] - start_xy) * 1000.0)
                if disp_mm > cube_push_mm:
                    cube_push_mm = disp_mm

            if attempt_active:
                if (not closed_cmd) or (q_after[GRIPPER_INDEX] <= grasp_detect and not both_contact):
                    if not attempt_grasped and q_after[GRIPPER_INDEX] <= grasp_detect:
                        pending_empty_retry = True
                if not closed_cmd:
                    attempt_active = False

            arm_req = float(np.max(np.abs(q_cmd_pol[:5] - q_pol_in[:5])))
            arm_moved = float(np.max(np.abs(q_after[:5] - q_before[:5])))
            if arm_req > 0.005 and arm_moved < 1e-3:
                stall_time_s += robot.dt
                cur_stall_s += robot.dt
                if cur_stall_s > max_stall_s:
                    max_stall_s = cur_stall_s
            else:
                cur_stall_s = 0.0

            prev_closed_cmd = closed_cmd
            if term or trunc:
                break
    finally:
        robot.close()

    success = bool(info["is_success"])
    return {
        "experiment": "E2",
        "deadband_name": db_name,
        "use_recovery": bool(use_recovery),
        "seed": int(seed),
        "camera_bias_max_m": float(camera.bias_max_m),
        "success": success,
        "end_reason": str(info["end_reason"]),
        "first_grasp_success": bool(first_grasp_success),
        "retry_count": int(retry_count),
        "recovery_count": int(runner.recovery_count),
        "recovery_triggers": [e["reason"] for e in trigger_events],
        "trigger_events": trigger_events,
        "guard_stats": guard_stats,
        "drops": int(info["drops"]),
        "dropped_end": bool(info["end_reason"] == "dropped"),
        "cube_push_mm": round(cube_push_mm, 2),
        "stall_time_s": round(stall_time_s, 3),
        "max_stall_s": round(max_stall_s, 3),
        "visible_fraction": round(visible_count / max(total_steps, 1), 4),
        "time_to_success_s": round(float(info["sim_time"]), 3) if success else None,
        "max_stage": int(info["max_stage"]),
        "sim_time_s": round(float(info["sim_time"]), 3),
    }


def _worker_task(job: tuple[str, dict[str, Any]]) -> dict[str, Any]:
    kind, kw = job
    if kind == "E1":
        return run_e1_episode(**kw)
    if kind == "E2":
        return run_e2_episode(**kw)
    raise ValueError(f"Unknown job kind: {kind}")


def _execute_jobs(jobs: list[tuple[str, dict[str, Any]]], workers: int) -> list[dict[str, Any]]:
    if workers <= 1:
        return [_worker_task(j) for j in jobs]
    results: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_worker_task, j) for j in jobs]
        for fut in as_completed(futs):
            results.append(fut.result())
    return results


def _summarize_e1(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    reasons: dict[str, int] = {}
    for r in rows:
        reasons[r["end_reason"]] = reasons.get(r["end_reason"], 0) + 1
    succ = sum(1 for r in rows if r["success"])
    succ_t = [r["time_to_success_s"] for r in rows if r["time_to_success_s"] is not None]
    return {
        "n": n,
        "success_count": succ,
        "success_rate": round(succ / max(n, 1), 3),
        "open_rate": round(sum(1 for r in rows if r["opened_gripper"]) / max(n, 1), 3),
        "reclose_rate": round(sum(1 for r in rows if r["reclose_attempts"] > 0) / max(n, 1), 3),
        "retry_grasp_rate": round(sum(1 for r in rows if r["retry_grasped"]) / max(n, 1), 3),
        "triggered_seeds": sum(1 for r in rows if r["recovery_count"] > 0),
        "mean_recovery_count": round(float(np.mean([r["recovery_count"] for r in rows])), 3),
        "mean_max_stall_s": round(float(np.mean([r["max_stall_s"] for r in rows])), 3),
        "mean_cube_push_mm": round(float(np.mean([r["cube_push_mm"] for r in rows])), 2),
        "mean_visible_fraction": round(float(np.mean([r["visible_fraction"] for r in rows])), 4),
        "mean_time_to_success_s": round(float(np.mean(succ_t)), 2) if succ_t else None,
        "end_reasons": reasons,
    }


def _summarize_e2(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    reasons: dict[str, int] = {}
    for r in rows:
        reasons[r["end_reason"]] = reasons.get(r["end_reason"], 0) + 1
    succ = sum(1 for r in rows if r["success"])
    fg = sum(1 for r in rows if r["first_grasp_success"])
    dropped_end = sum(1 for r in rows if r["dropped_end"])
    any_drop_seeds = sum(1 for r in rows if r["drops"] > 0)
    stalls = [r["max_stall_s"] for r in rows]
    succ_t = [r["time_to_success_s"] for r in rows if r["time_to_success_s"] is not None]
    return {
        "n": n,
        "success_count": succ,
        "success_rate": round(succ / max(n, 1), 3),
        "first_grasp_count": fg,
        "first_grasp_rate": round(fg / max(n, 1), 3),
        "mean_retry_count": round(float(np.mean([r["retry_count"] for r in rows])), 3),
        "triggered_seeds": sum(1 for r in rows if r["recovery_count"] > 0),
        "mean_recovery_count": round(float(np.mean([r["recovery_count"] for r in rows])), 3),
        "dropped_end_count": dropped_end,
        "any_drop_seeds": any_drop_seeds,
        "total_drops": int(sum(r["drops"] for r in rows)),
        "mean_max_stall_s": round(float(np.mean(stalls)), 3),
        "median_max_stall_s": round(float(np.median(stalls)), 3),
        "p95_max_stall_s": round(float(np.percentile(stalls, 95)), 3),
        "worst_max_stall_s": round(float(np.max(stalls)), 3),
        "mean_stall_time_s": round(float(np.mean([r["stall_time_s"] for r in rows])), 3),
        "mean_cube_push_mm": round(float(np.mean([r["cube_push_mm"] for r in rows])), 2),
        "mean_visible_fraction": round(float(np.mean([r["visible_fraction"] for r in rows])), 4),
        "mean_time_to_success_s": round(float(np.mean(succ_t)), 2) if succ_t else None,
        "end_reasons": reasons,
    }


def _summarize_e3(rows_on: list[dict[str, Any]]) -> dict[str, Any]:
    """E3: recovery ON 발동 원인(empty_close vs arm_stall) 및 stage=4 오탐·release_hold_guard 집계."""
    all_events: list[dict[str, Any]] = []
    by_group: dict[str, dict[str, Any]] = {}

    for r in rows_on:
        gkey = r.get("deadband_name") or f"E1_push{r['push_mm']}"
        g = by_group.setdefault(gkey, {
            "episodes": 0,
            "triggered_episodes": 0,
            "total_triggers": 0,
            "empty_close": 0,
            "arm_stall": 0,
            "stage_counts": {},
            "stage4_triggers": 0,
            "stage4_arm_stall_triggers": 0,
            "grasped_arm_stall_triggers": 0,
            "release_guard_active_steps": 0,
            "release_guard_blocked_stall_steps": 0,
            "release_guard_blocked_episodes": 0,
        })
        g["episodes"] += 1
        if r["recovery_count"] > 0:
            g["triggered_episodes"] += 1
        gs = r.get("guard_stats", {})
        act_steps = int(gs.get("active_steps", 0))
        blk_steps = int(gs.get("blocked_stall_steps", 0))
        g["release_guard_active_steps"] += act_steps
        g["release_guard_blocked_stall_steps"] += blk_steps
        if blk_steps > 0:
            g["release_guard_blocked_episodes"] += 1

        for ev in r.get("trigger_events", []):
            reason = ev["reason"]
            st = int(ev["stage"])
            g["total_triggers"] += 1
            if reason == "empty_close":
                g["empty_close"] += 1
            elif reason == "arm_stall":
                g["arm_stall"] += 1
                if ev.get("grasped_est"):
                    g["grasped_arm_stall_triggers"] += 1
            g["stage_counts"][str(st)] = g["stage_counts"].get(str(st), 0) + 1
            if st == 4:
                g["stage4_triggers"] += 1
                if reason == "arm_stall":
                    g["stage4_arm_stall_triggers"] += 1
            all_events.append({"group": gkey, "seed": r["seed"], **ev})

    e2_only = [v for k, v in by_group.items() if not k.startswith("E1_")]
    return {
        "by_group": by_group,
        "e2_totals": {
            "episodes": sum(v["episodes"] for v in e2_only),
            "triggered_episodes": sum(v["triggered_episodes"] for v in e2_only),
            "total_triggers": sum(v["total_triggers"] for v in e2_only),
            "empty_close": sum(v["empty_close"] for v in e2_only),
            "arm_stall": sum(v["arm_stall"] for v in e2_only),
            "stage4_triggers": sum(v["stage4_triggers"] for v in e2_only),
            "stage4_arm_stall_triggers": sum(v["stage4_arm_stall_triggers"] for v in e2_only),
            "grasped_arm_stall_triggers": sum(v["grasped_arm_stall_triggers"] for v in e2_only),
            "release_guard_active_steps": sum(v["release_guard_active_steps"] for v in e2_only),
            "release_guard_blocked_stall_steps": sum(v["release_guard_blocked_stall_steps"] for v in e2_only),
            "release_guard_blocked_episodes": sum(v["release_guard_blocked_episodes"] for v in e2_only),
        },
        "events": all_events,
    }


def _render_markdown(out_dir: Path, payload: dict[str, Any]) -> None:
    e1 = payload["e1"]
    e2 = payload["e2"]
    e3 = payload["e3"]
    rn = payload["real_yaml_runner"]

    lines: list[str] = [
        "# Policy Probe Post-Fix Verification (I8: Before A7 vs After I8)",
        "",
        f"- Seeds: E1=`{payload['meta']['e1_seeds_per_push']}×2={payload['meta']['e1_seeds_per_push']*2}`, E2=`{payload['meta']['e2_seeds']}`",
        f"- Active `real.yaml` runner P0/recovery params: `trim_ki={rn['trim_ki']}`, `freeze_vision_dist_m={rn['freeze_vision_dist_m']}`, `freeze_vision_max_z_m={rn['freeze_vision_max_z_m']}`, `close_hold_q_rad={rn['close_hold_q_rad']}`, `floor_anti_windup_z_m={rn['floor_anti_windup_z_m']}`, `empty_close_detect_s={rn['empty_close_detect_s']}`, `stall_detect_s={rn['stall_detect_s']}`, `max_retries={rn['max_retries']}`",
        f"- CameraModel `bias_max_m`: `{payload['meta']['camera_bias_max_m']}` (A7 Before had `0.0` bug in `PRESETS['day1_planA']`)",
        "",
        "## E1: P1(b) Post-Empty-Close State Injection + PlanA (`gp_z=0.015`, `est=0.3257`)",
        "",
        "| Period | Variant | Push (mm) | N | Success | Open | Reclose | Retry Grasp | Triggered | Mean Rec | End Reasons |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        f"| Before (A7) | PlanA + Rec OFF | all | 20 | 0/20 (0.0%) | - | 0.80 | 0.50 | 0/20 | 0.00 | `{A7_BASELINE['e1_p1b_planA_off']['end_reasons']}` |",
        f"| Before (A7) | PlanA + Proto Rec ON | all | 20 | 9/20 (45.0%) | - | - | - | 19/20 | 1.10 | `{A7_BASELINE['e1_p1b_planA_on_proto']['end_reasons']}` |",
    ]

    for key, label in [
        ("off_all", "After (I8) | PlanA Fixed + Rec OFF | all"),
        ("off_push10", "After (I8) | PlanA Fixed + Rec OFF | 10"),
        ("off_push20", "After (I8) | PlanA Fixed + Rec OFF | 20"),
        ("on_all", "After (I8) | PlanA Fixed + Rec ON | all"),
        ("on_push10", "After (I8) | PlanA Fixed + Rec ON | 10"),
        ("on_push20", "After (I8) | PlanA Fixed + Rec ON | 20"),
    ]:
        s = e1["summary"][key]
        lines.append(
            f"| {label} | {s['n']} | {s['success_count']}/{s['n']} ({s['success_rate']*100:.1f}%) | "
            f"{s['open_rate']:.2f} | {s['reclose_rate']:.2f} | {s['retry_grasp_rate']:.2f} | "
            f"{s['triggered_seeds']}/{s['n']} | {s['mean_recovery_count']:.2f} | `{s['end_reasons']}` |"
        )

    lines += [
        "",
        "## E2: Closed-Loop `day1_planA` at `(0.303, 0.0, 0.05)` (Before A7 vs After I8)",
        "",
        "| Deadband | Period / Variant | N | Success | First Grasp | Mean Retry | Mean Rec | Dropped End | Mean Max Stall (s) | Mean Push (mm) | End Reasons |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]

    e2_table_specs = [
        ("db=0.04", "Before (A7) PlanA OFF", A7_BASELINE["e2_db04_off"], True),
        ("db=0.04", "Before (A7) Proto ON (spec 1.0s)", A7_BASELINE["e2_db04_on_spec"], True),
        ("db=0.04", "Before (A7) Proto ON (tuned 2.5s)", A7_BASELINE["e2_db04_on_tuned"], True),
        ("db=0.04", "After (I8) PlanA Fixed + Rec OFF", e2["summary"]["db_0p04_off"], False),
        ("db=0.04", "After (I8) PlanA Fixed + Rec ON", e2["summary"]["db_0p04_on"], False),
        ("db=0.015", "Before (A7) PlanA OFF", A7_BASELINE["e2_db015_off"], True),
        ("db=0.015", "Before (A7) Proto ON (tuned 2.5s)", A7_BASELINE["e2_db015_on_tuned"], True),
        ("db=0.015", "After (I8) PlanA Fixed + Rec OFF", e2["summary"]["db_0p015_off"], False),
        ("db=0.015", "After (I8) PlanA Fixed + Rec ON", e2["summary"]["db_0p015_on"], False),
        ("joint_db", "Before (A7) PlanA OFF", A7_BASELINE["e2_joint_db_off"], True),
        ("joint_db", "After (I8) PlanA Fixed + Rec OFF", e2["summary"]["joint_db_off"], False),
        ("joint_db", "After (I8) PlanA Fixed + Rec ON", e2["summary"]["joint_db_on"], False),
    ]
    for db_lbl, var_lbl, s, is_before in e2_table_specs:
        fg_str = f"{s['first_grasp_count']}/{s['n']} ({s['first_grasp_rate']*100:.0f}%)" if not is_before else "-"
        retry_str = f"{s['mean_retry_count']:.3f}" if "mean_retry_count" in s else "-"
        rec_str = f"{s.get('mean_recovery_count', 0.0):.2f}"
        drop_val = s["dropped"] if is_before else s["dropped_end_count"]
        push_str = f"{s['mean_cube_push_mm']:.2f}" if (not is_before and s.get("mean_cube_push_mm") is not None) else "-"
        lines.append(
            f"| {db_lbl} | {var_lbl} | {s['n']} | {s['success_count']}/{s['n']} ({s['success_rate']*100:.1f}%) | "
            f"{fg_str} | {retry_str} | {rec_str} | {drop_val} | {s['mean_max_stall_s']:.2f} | {push_str} | `{s['end_reasons']}` |"
        )

    lines += [
        "",
        "## Delta Summary (Recovery OFF->ON & Before A7->After I8)",
        "",
        "| Comparison | Before / OFF | After / ON | Delta (%p) |",
        "|---|---|---|---:|",
    ]
    deltas = payload["deltas"]
    for row in deltas:
        lines.append(
            f"| {row['label']} | {row['base_str']} | {row['new_str']} | {row['delta_pp']:+.1f}%p |"
        )

    lines += [
        "",
        "## E3: Recovery Trigger Ablation & `release_hold_guard` Check (Recovery ON)",
        "",
        "| Group | Episodes | Triggered | Total Triggers | `empty_close` | `arm_stall` | `stage=4` False Triggers | Guard Active Steps | Guard Blocked Stall Steps (Ep) | Stage Distribution |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for gkey, g in e3["by_group"].items():
        lines.append(
            f"| {gkey} | {g['episodes']} | {g['triggered_episodes']} | {g['total_triggers']} | "
            f"{g['empty_close']} | {g['arm_stall']} | {g['stage4_triggers']} | "
            f"{g['release_guard_active_steps']} | {g['release_guard_blocked_stall_steps']} ({g['release_guard_blocked_episodes']}) | `{g['stage_counts']}` |"
        )
    et = e3["e2_totals"]
    lines.append(
        f"| **E2 Total** | **{et['episodes']}** | **{et['triggered_episodes']}** | **{et['total_triggers']}** | "
        f"**{et['empty_close']}** | **{et['arm_stall']}** | **{et['stage4_triggers']}** | "
        f"**{et['release_guard_active_steps']}** | **{et['release_guard_blocked_stall_steps']} ({et['release_guard_blocked_episodes']})** | - |"
    )

    (out_dir / "summary_tables.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _render_plot(out_dir: Path, payload: dict[str, Any]) -> None:
    e1_s = payload["e1"]["summary"]
    e2_s = payload["e2"]["summary"]
    e3_g = payload["e3"]["by_group"]

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.8))

    # Panel 1: E1 P1(b) Before vs After
    ax = axes[0]
    e1_items = [
        ("A7 OFF\n(Before)", A7_BASELINE["e1_p1b_planA_off"]["success_rate"] * 100.0, "#7f7f7f"),
        ("A7 ON\n(Proto)", A7_BASELINE["e1_p1b_planA_on_proto"]["success_rate"] * 100.0, "#ff7f0e"),
        ("I8 OFF\n(P0 Fixed)", e1_s["off_all"]["success_rate"] * 100.0, "#1f77b4"),
        ("I8 ON\n(RecWrapper)", e1_s["on_all"]["success_rate"] * 100.0, "#2ca02c"),
    ]
    ax.bar(range(len(e1_items)), [x[1] for x in e1_items], color=[x[2] for x in e1_items], width=0.55)
    ax.set_xticks(range(len(e1_items)))
    ax.set_xticklabels([x[0] for x in e1_items], fontsize=8.5)
    ax.set_ylim(0, 110)
    ax.set_ylabel("Success Rate [%]")
    ax.set_title("E1: P1(b) Post-Empty-Close + PlanA")
    for i, (_, val, _) in enumerate(e1_items):
        ax.text(i, val + 2.5, f"{val:.0f}%", ha="center", fontsize=8.5, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)

    # Panel 2: E2 Closed-loop day1_planA grouped bars
    ax = axes[1]
    groups = [
        ("db=0.04", A7_BASELINE["e2_db04_off"]["success_rate"] * 100, e2_s["db_0p04_off"]["success_rate"] * 100, e2_s["db_0p04_on"]["success_rate"] * 100),
        ("db=0.015", A7_BASELINE["e2_db015_off"]["success_rate"] * 100, e2_s["db_0p015_off"]["success_rate"] * 100, e2_s["db_0p015_on"]["success_rate"] * 100),
        ("joint_db", A7_BASELINE["e2_joint_db_off"]["success_rate"] * 100, e2_s["joint_db_off"]["success_rate"] * 100, e2_s["joint_db_on"]["success_rate"] * 100),
    ]
    x = np.arange(len(groups))
    w = 0.25
    b1 = ax.bar(x - w, [g[1] for g in groups], width=w, color="#7f7f7f", label="Before (A7 OFF)")
    b2 = ax.bar(x, [g[2] for g in groups], width=w, color="#1f77b4", label="After (I8 OFF)")
    b3 = ax.bar(x + w, [g[3] for g in groups], width=w, color="#2ca02c", label="After (I8 ON)")
    ax.set_xticks(x)
    ax.set_xticklabels([g[0] for g in groups], fontsize=9)
    ax.set_ylim(0, 112)
    ax.set_ylabel("Success Rate [%]")
    ax.set_title("E2: Closed-Loop day1_planA (bias_max=10.1 mm)")
    ax.legend(fontsize=7.5, loc="upper right")
    for bars in (b1, b2, b3):
        for rect in bars:
            h = rect.get_height()
            ax.text(rect.get_x() + rect.get_width() / 2.0, h + 2.0, f"{h:.0f}%", ha="center", fontsize=7.5)
    ax.grid(axis="y", alpha=0.25)

    # Panel 3: E3 Trigger breakdown (empty_close vs arm_stall vs stage4 false)
    ax = axes[2]
    gkeys = ["db_0p04", "db_0p015", "joint_db", "E1_push10", "E1_push20"]
    glabels = ["E2\ndb=0.04", "E2\ndb=0.015", "E2\njoint_db", "E1\npush10", "E1\npush20"]
    empty_c = [e3_g.get(k, {}).get("empty_close", 0) for k in gkeys]
    stall_c = [e3_g.get(k, {}).get("arm_stall", 0) for k in gkeys]
    st4_c = [e3_g.get(k, {}).get("stage4_triggers", 0) for k in gkeys]
    x3 = np.arange(len(gkeys))
    ax.bar(x3, empty_c, width=0.5, color="#1f77b4", label="empty_close")
    ax.bar(x3, stall_c, width=0.5, bottom=empty_c, color="#ff7f0e", label="arm_stall")
    ax.plot(x3, st4_c, "ro--", lw=1.2, ms=5, label="stage=4 false")
    ax.set_xticks(x3)
    ax.set_xticklabels(glabels, fontsize=8)
    ax.set_ylabel("Trigger Count")
    ax.set_title("E3: Recovery Triggers & Stage=4 False Rate")
    ax.legend(fontsize=7.5)
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle("I8 Verification: Before (A7) vs After (P0 + RecoveryWrapper)", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_dir / "before_after_comparison.png", dpi=150)
    plt.close(fig)


def run_suite(*, quick: bool, out_dir: Path, workers: int) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    e1_seeds = 2 if quick else 10
    e2_seeds = 2 if quick else 20

    # E1 jobs: push in (10, 20) x recovery in (False, True) x seeds
    e1_jobs: list[tuple[str, dict[str, Any]]] = [
        ("E1", {"push_mm": p, "seed": s, "use_recovery": rec})
        for rec in (False, True)
        for p in (10, 20)
        for s in range(e1_seeds)
    ]
    # E2 jobs: 3 deadbands x recovery in (False, True) x seeds
    db_configs: list[tuple[str, float | list[float]]] = [
        ("db_0p04", 0.04),
        ("db_0p015", 0.015),
        ("joint_db", JOINT_DB_A5),
    ]
    e2_jobs: list[tuple[str, dict[str, Any]]] = [
        ("E2", {"db_name": name, "deadband_rad": db, "seed": s, "use_recovery": rec})
        for name, db in db_configs
        for rec in (False, True)
        for s in range(e2_seeds)
    ]

    print(f"[I8] Running E1 ({len(e1_jobs)} episodes) + E2 ({len(e2_jobs)} episodes) with workers={workers}...")
    e1_rows = _execute_jobs(e1_jobs, workers=workers)
    e1_rows.sort(key=lambda r: (int(r["use_recovery"]), int(r["push_mm"]), int(r["seed"])))

    e2_rows = _execute_jobs(e2_jobs, workers=workers)
    e2_rows.sort(key=lambda r: (r["deadband_name"], int(r["use_recovery"]), int(r["seed"])))

    e1_summary = {
        "off_all": _summarize_e1([r for r in e1_rows if not r["use_recovery"]]),
        "off_push10": _summarize_e1([r for r in e1_rows if not r["use_recovery"] and r["push_mm"] == 10]),
        "off_push20": _summarize_e1([r for r in e1_rows if not r["use_recovery"] and r["push_mm"] == 20]),
        "on_all": _summarize_e1([r for r in e1_rows if r["use_recovery"]]),
        "on_push10": _summarize_e1([r for r in e1_rows if r["use_recovery"] and r["push_mm"] == 10]),
        "on_push20": _summarize_e1([r for r in e1_rows if r["use_recovery"] and r["push_mm"] == 20]),
    }

    e2_summary: dict[str, Any] = {}
    for name, _ in db_configs:
        for rec in (False, True):
            tag = f"{name}_{'on' if rec else 'off'}"
            sub = [r for r in e2_rows if r["deadband_name"] == name and r["use_recovery"] == rec]
            e2_summary[tag] = _summarize_e2(sub)

    e3_summary = _summarize_e3([r for r in (e1_rows + e2_rows) if r["use_recovery"]])

    deltas = [
        {
            "label": "E1 P1(b)+PlanA: I8 OFF vs I8 ON",
            "base_str": f"{e1_summary['off_all']['success_count']}/{e1_summary['off_all']['n']} ({e1_summary['off_all']['success_rate']*100:.1f}%)",
            "new_str": f"{e1_summary['on_all']['success_count']}/{e1_summary['on_all']['n']} ({e1_summary['on_all']['success_rate']*100:.1f}%)",
            "delta_pp": round((e1_summary["on_all"]["success_rate"] - e1_summary["off_all"]["success_rate"]) * 100.0, 1),
        },
        {
            "label": "E1 P1(b)+PlanA: A7 OFF -> I8 OFF (P0 fix effect)",
            "base_str": "0/20 (0.0%)",
            "new_str": f"{e1_summary['off_all']['success_count']}/{e1_summary['off_all']['n']} ({e1_summary['off_all']['success_rate']*100:.1f}%)",
            "delta_pp": round((e1_summary["off_all"]["success_rate"] - A7_BASELINE["e1_p1b_planA_off"]["success_rate"]) * 100.0, 1),
        },
        {
            "label": "E1 P1(b)+PlanA: A7 Proto ON -> I8 RecWrapper ON",
            "base_str": "9/20 (45.0%)",
            "new_str": f"{e1_summary['on_all']['success_count']}/{e1_summary['on_all']['n']} ({e1_summary['on_all']['success_rate']*100:.1f}%)",
            "delta_pp": round((e1_summary["on_all"]["success_rate"] - A7_BASELINE["e1_p1b_planA_on_proto"]["success_rate"]) * 100.0, 1),
        },
        {
            "label": "E2 db=0.04: I8 OFF vs I8 ON",
            "base_str": f"{e2_summary['db_0p04_off']['success_count']}/{e2_summary['db_0p04_off']['n']} ({e2_summary['db_0p04_off']['success_rate']*100:.1f}%)",
            "new_str": f"{e2_summary['db_0p04_on']['success_count']}/{e2_summary['db_0p04_on']['n']} ({e2_summary['db_0p04_on']['success_rate']*100:.1f}%)",
            "delta_pp": round((e2_summary["db_0p04_on"]["success_rate"] - e2_summary["db_0p04_off"]["success_rate"]) * 100.0, 1),
        },
        {
            "label": "E2 db=0.04: A7 PlanA OFF -> I8 PlanA Fixed OFF",
            "base_str": "9/20 (45.0%)",
            "new_str": f"{e2_summary['db_0p04_off']['success_count']}/{e2_summary['db_0p04_off']['n']} ({e2_summary['db_0p04_off']['success_rate']*100:.1f}%)",
            "delta_pp": round((e2_summary["db_0p04_off"]["success_rate"] - A7_BASELINE["e2_db04_off"]["success_rate"]) * 100.0, 1),
        },
        {
            "label": "E2 db=0.04: A7 Proto ON (tuned) -> I8 RecWrapper ON",
            "base_str": "8/20 (40.0%)",
            "new_str": f"{e2_summary['db_0p04_on']['success_count']}/{e2_summary['db_0p04_on']['n']} ({e2_summary['db_0p04_on']['success_rate']*100:.1f}%)",
            "delta_pp": round((e2_summary["db_0p04_on"]["success_rate"] - A7_BASELINE["e2_db04_on_tuned"]["success_rate"]) * 100.0, 1),
        },
        {
            "label": "E2 db=0.015: I8 OFF vs I8 ON",
            "base_str": f"{e2_summary['db_0p015_off']['success_count']}/{e2_summary['db_0p015_off']['n']} ({e2_summary['db_0p015_off']['success_rate']*100:.1f}%)",
            "new_str": f"{e2_summary['db_0p015_on']['success_count']}/{e2_summary['db_0p015_on']['n']} ({e2_summary['db_0p015_on']['success_rate']*100:.1f}%)",
            "delta_pp": round((e2_summary["db_0p015_on"]["success_rate"] - e2_summary["db_0p015_off"]["success_rate"]) * 100.0, 1),
        },
        {
            "label": "E2 db=0.015: A7 PlanA OFF -> I8 PlanA Fixed ON",
            "base_str": "17/20 (85.0%)",
            "new_str": f"{e2_summary['db_0p015_on']['success_count']}/{e2_summary['db_0p015_on']['n']} ({e2_summary['db_0p015_on']['success_rate']*100:.1f}%)",
            "delta_pp": round((e2_summary["db_0p015_on"]["success_rate"] - A7_BASELINE["e2_db015_off"]["success_rate"]) * 100.0, 1),
        },
        {
            "label": "E2 joint_db: I8 OFF vs I8 ON",
            "base_str": f"{e2_summary['joint_db_off']['success_count']}/{e2_summary['joint_db_off']['n']} ({e2_summary['joint_db_off']['success_rate']*100:.1f}%)",
            "new_str": f"{e2_summary['joint_db_on']['success_count']}/{e2_summary['joint_db_on']['n']} ({e2_summary['joint_db_on']['success_rate']*100:.1f}%)",
            "delta_pp": round((e2_summary["joint_db_on"]["success_rate"] - e2_summary["joint_db_off"]["success_rate"]) * 100.0, 1),
        },
        {
            "label": "E2 joint_db: A7 PlanA OFF -> I8 PlanA Fixed ON",
            "base_str": "2/20 (10.0%)",
            "new_str": f"{e2_summary['joint_db_on']['success_count']}/{e2_summary['joint_db_on']['n']} ({e2_summary['joint_db_on']['success_rate']*100:.1f}%)",
            "delta_pp": round((e2_summary["joint_db_on"]["success_rate"] - A7_BASELINE["e2_joint_db_off"]["success_rate"]) * 100.0, 1),
        },
    ]

    rn_cfg = build_adapter_cfg({"plan_a": True}, None)
    payload: dict[str, Any] = {
        "meta": {
            "quick": bool(quick),
            "e1_seeds_per_push": e1_seeds,
            "e2_seeds": e2_seeds,
            "camera_bias_max_m": float(e2_rows[0]["camera_bias_max_m"]) if e2_rows else None,
        },
        "real_yaml_runner": {
            k: rn_cfg.get(k)
            for k in (
                "trim_ki", "trim_max_rad", "trim_deadzone_rad", "floor_anti_windup_z_m",
                "freeze_vision_dist_m", "freeze_vision_max_z_m",
                "close_hold_q_rad", "close_hold_max_s", "close_hold_stall_s", "close_hold_open_thresh",
                "recovery_enabled", "empty_close_detect_s", "stall_detect_s",
                "retreat_lift_z_m", "wait_visible_frames", "max_retries",
            )
        },
        "a7_baseline": A7_BASELINE,
        "e1": {"summary": e1_summary, "rows": e1_rows},
        "e2": {"summary": e2_summary, "rows": e2_rows},
        "e3": e3_summary,
        "deltas": deltas,
    }

    (out_dir / "results.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    _render_markdown(out_dir, payload)
    _render_plot(out_dir, payload)
    print("[I8] Saved results.json, summary_tables.md, before_after_comparison.png to", out_dir)
    return payload


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="2시드 빠른 동작 확인")
    ap.add_argument("--out", default="reports/policy_probe_post", help="출력 디렉터리 (상대경로 시 termproject 기준)")
    ap.add_argument("--workers", type=int, default=4, help="병렬 워커 수 (기본 4)")
    args = ap.parse_args()

    out_p = Path(args.out)
    if not out_p.is_absolute():
        out_p = ROOT / out_p
    payload = run_suite(quick=bool(args.quick), out_dir=out_p, workers=max(1, int(args.workers)))
    print("E1 summary:", {k: v["success_rate"] for k, v in payload["e1"]["summary"].items()})
    print("E2 summary:", {k: v["success_rate"] for k, v in payload["e2"]["summary"].items()})
    print("E3 totals:", payload["e3"]["e2_totals"])


if __name__ == "__main__":
    main()
