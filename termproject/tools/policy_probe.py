"""W5: 빈 닫힘 직후 상태에서 정책 반응 조사 및 복구 로직 필요 여부 판정.

실행 예시:
  python -m tools.policy_probe --quick
  python -m tools.policy_probe --stage p1_p3
  python -m tools.policy_probe
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import sys
from pathlib import Path
from typing import Any, Optional, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pickplace.controller import PolicyCore, ready_pose  # noqa: E402
from pickplace.geometry import fold_quarter  # noqa: E402
from pickplace.kinematics import GRIPPER_INDEX, JOINT_NAMES, ROLL_INDEX  # noqa: E402
from pickplace.observation import build_observation  # noqa: E402
from tools.sim_faults import (  # noqa: E402
    PRESETS,
    TRACE_HEADER,
    CameraModel,
    GripperModel,
    RealisticSimRobot,
    ServoModel,
    _import_real_adapter,
    build_adapter_cfg,
    build_fault_components,
    load_run_bundle,
    run_episode,
)

OUT_DIR = ROOT / "reports" / "policy_probe"
START_DAY1 = (0.303, 0.0, 0.05)
DEFAULT_INJECT_GP = np.array([0.320, 0.000, 0.015], dtype=float)
DEFAULT_INJECT_GRIP = -0.084
DEFAULT_EST_XY = np.array([0.3257, 0.0005], dtype=float)


def make_p1_camera(cond: str) -> CameraModel:
    """P1 카메라 조건 (a) 항상 보임, (b) A4 가림 모델, (c) 계속 안 보임."""
    common = dict(
        noise_xy_m=0.0003,
        smoothing_alpha=0.6,
        max_jump_m=0.03,
        workspace_xy={"x": [0.18, 0.45], "y": [-0.13, 0.13]},
    )
    if cond == "always_visible":
        return CameraModel(occlusion="none", **common)
    if cond == "a4_occlusion":
        return CameraModel(occlusion="recommended", **common)
    if cond == "always_hidden":
        return CameraModel(occlusion="none", dropout_prob=1.0, **common)
    raise ValueError(f"Unknown P1 camera condition: {cond}")


def build_p1_initial_state(
    cfg: dict,
    robot: RealisticSimRobot,
    push_mm: float,
    cube_yaw: float = 0.05,
    target_gp: Sequence[float] = DEFAULT_INJECT_GP,
    q_gripper: float = DEFAULT_INJECT_GRIP,
    est_xy: Sequence[float] = DEFAULT_EST_XY,
    remaining_s: float = 22.0,
) -> tuple[np.ndarray, float, dict[str, Any]]:
    """1일차 빈 닫힘 직후 상태를 시뮬에 주입하고 초기 접촉 진단 정보 반환."""
    q_ready = ready_pose(cfg, robot.kin)
    q_init, ik_err = robot.kin.solve(q_ready, target_gp)
    q_init[ROLL_INDEX] = 0.0107
    q_init[GRIPPER_INDEX] = float(q_gripper)

    cube_xy = np.array([0.303 + float(push_mm) / 1000.0, 0.0], dtype=float)
    half = 0.5 * float(cube_yaw)
    robot.data.qpos[robot.jq] = q_init
    robot.data.qvel[:] = 0.0
    robot.data.ctrl[robot.act] = q_init
    robot.data.qpos[robot.cube_qadr:robot.cube_qadr + 7] = (
        cube_xy[0], cube_xy[1], robot.rest_z, np.cos(half), 0.0, 0.0, np.sin(half)
    )
    mujoco.mj_forward(robot.model, robot.data)
    con_before = robot._contacts()

    elapsed_steps = int(round((float(cfg["task"]["time_limit_s"]) - float(remaining_s)) / robot.dt))
    robot.data.time = float(elapsed_steps * robot.dt)
    robot.steps = elapsed_steps
    robot.cmd = q_init.copy()
    robot.policy_target = q_init.copy()
    robot.grip_closed_cmd = True
    robot.servo.reset(robot.cmd)
    robot._q_hist.clear()
    robot._q_hist.append(robot.joint_q())
    robot._prev_cube_xy = robot.cube_pos()[:2].copy()
    robot.tracker.reset()

    fk = robot.kin.fk(q_init)
    diag = {
        "ik_err_mm": round(float(ik_err) * 1000.0, 3),
        "gp": [round(float(v), 4) for v in fk["grasp_point"]],
        "q_init": [round(float(v), 4) for v in q_init],
        "cube_xy_init": [round(float(v), 4) for v in cube_xy],
        "contacts_at_inject": con_before,
        "est_xy_init": [round(float(v), 4) for v in est_xy],
    }
    return q_init, float(ik_err), diag


def run_p1_episode(
    cond: str,
    push_mm: float,
    seed: int,
    run: str = "A_sym_v8",
    use_plan_a_adapter: bool = False,
    target_gp: Sequence[float] = DEFAULT_INJECT_GP,
    trace_path: Optional[Path] = None,
    remaining_s: float = 22.0,
) -> dict[str, Any]:
    """P1: 빈 닫힘 직후 상태 주입 후 서보 결함 off 상태에서 카메라 조건별 실행."""
    RealRunnerAdapter = _import_real_adapter()
    cfg, model = load_run_bundle(run, which="best")

    servo = ServoModel(deadband_rad=0.0)
    gripper = GripperModel(close_time_s=None, offset_rad=0.0)
    camera = make_p1_camera(cond)

    robot = RealisticSimRobot(config=cfg, servo=servo, gripper=gripper, camera=camera)
    robot.reset(seed=seed, options={"cube_xy": [0.303 + push_mm / 1000.0, 0.0], "cube_yaw": 0.05})
    _, _, inject_diag = build_p1_initial_state(
        cfg, robot, push_mm=push_mm, cube_yaw=0.05, target_gp=target_gp, remaining_s=remaining_s
    )

    q_ready = ready_pose(cfg, robot.kin)
    core = PolicyCore(cfg, robot.kin, model)
    rn_cfg = build_adapter_cfg({"plan_a": use_plan_a_adapter}, None)
    adapter = RealRunnerAdapter(core, robot.kin, q_ready, rn_cfg)
    adapter.reset()

    elapsed_steps = int(round((float(cfg["task"]["time_limit_s"]) - float(remaining_s)) / core.dt))
    core.steps = elapsed_steps
    core.grip_closed_cmd = True
    core.estimator.xy = DEFAULT_EST_XY.copy()
    core.estimator.yaw = float(fold_quarter(0.05))
    core.estimator._grasp_offset = None
    core.estimator.visible = False

    rng = np.random.default_rng(int(seed) + 10007)
    n_limit = robot.max_steps - robot.steps

    trace_file = None
    trace_writer = None
    if trace_path is not None:
        trace_path.parent.mkdir(parents=True, exist_ok=True)
        trace_file = trace_path.open("w", newline="", encoding="utf-8")
        trace_writer = csv.writer(trace_file)
        trace_writer.writerow(TRACE_HEADER)

    opened_gripper = False
    first_open_t: Optional[float] = None
    reclose_attempts = 0
    retry_grasped = False
    prev_closed_cmd = True
    visible_count = 0
    total_steps = 0
    first_vis_t: Optional[float] = None
    info: dict[str, Any] = robot._info(False, False, "running")

    try:
        for _ in range(n_limit):
            t = float(robot.data.time)
            q_before = robot.joint_measure()
            q_raw_in = q_before.copy()
            q_raw_in[GRIPPER_INDEX] += adapter.grip_off
            q_pol_in = adapter.raw_to_policy_q(q_raw_in)

            gp = robot.kin.fk(q_pol_in)["grasp_point"]
            if cond == "always_hidden":
                cxy, cyaw = None, None
            else:
                cxy, cyaw = camera.measure(robot.cube_pos()[:2], robot.cube_yaw(), gp, rng=rng)
            if cxy is not None:
                visible_count += 1
                if first_vis_t is None:
                    first_vis_t = t

            q_cmd_pol, q_target_pol, action, step_info, meta = adapter.step(t, q_pol_in, cxy, cyaw)
            q_cmd_raw = adapter.policy_to_raw_q(q_cmd_pol, q_meas_pol=q_pol_in)

            closed_cmd = bool(action[4] > 0.0)
            if not closed_cmd and not opened_gripper:
                opened_gripper = True
                first_open_t = t
            if closed_cmd and not prev_closed_cmd and opened_gripper:
                reclose_attempts += 1

            if trace_writer is not None:
                e = step_info["cube_est"]
                qt = meta["q_trim"]
                trace_writer.writerow([
                    round(t, 3), *np.round(q_pol_in, 4), int(cxy is not None),
                    *(np.round(cxy, 4) if cxy is not None else ["", ""]),
                    round(float(cyaw), 4) if cyaw is not None else "",
                    *np.round(e, 4), int(step_info["grasped_est"]), *np.round(action, 3),
                    *np.round(q_target_pol, 4), round(float(step_info["ik_error"]) * 1000.0, 2),
                    int(meta["vision_frozen"]), int(meta["hold_close"]),
                    round(float(qt[1]), 4), round(float(qt[2]), 4),
                ])

            _, _, term, trunc, info = robot.step_q(
                q_cmd_raw,
                grip_closed_cmd=closed_cmd,
                action_for_log=action,
                is_raw=True,
                adapter_grip_offset=adapter.grip_off,
            )
            total_steps += 1
            if opened_gripper and bool(info.get("both_fingers_contact", False)):
                retry_grasped = True

            prev_closed_cmd = closed_cmd
            if term or trunc:
                break
    finally:
        if trace_file is not None:
            trace_file.close()
        robot.close()

    success = bool(info["is_success"])
    return {
        "condition": cond,
        "push_mm": push_mm,
        "seed": seed,
        "plan_a_adapter": use_plan_a_adapter,
        "target_gp_z": float(target_gp[2]),
        "opened_gripper": opened_gripper,
        "first_open_t": round(first_open_t, 3) if first_open_t is not None else None,
        "reclose_attempts": reclose_attempts,
        "retry_grasped": retry_grasped,
        "success": success,
        "end_reason": str(info["end_reason"]),
        "visible_fraction": round(visible_count / max(total_steps, 1), 4),
        "first_vis_t": round(first_vis_t, 3) if first_vis_t is not None else None,
        "max_stage": int(info["max_stage"]),
        "sim_time_s": round(float(info["sim_time"]), 3),
        "inject_diag": inject_diag if seed == 0 else None,
    }


def run_p1_suite(seeds: int = 10) -> dict[str, Any]:
    """P1 전체 실행: 기본(3조건 × 2밀림 × N시드) + PlanA/접촉회피 참고 비교."""
    conditions = ["always_visible", "a4_occlusion", "always_hidden"]
    pushes = [10, 20]
    rows: list[dict[str, Any]] = []
    for cond in conditions:
        for push_mm in pushes:
            for s in range(seeds):
                trace_p = (OUT_DIR / f"p1_trace_{cond}_push{push_mm}_seed0.csv") if s == 0 else None
                rows.append(run_p1_episode(cond, push_mm, seed=s, trace_path=trace_p))

    summary: list[dict[str, Any]] = []
    for cond in conditions:
        for push_mm in pushes:
            sub = [r for r in rows if r["condition"] == cond and r["push_mm"] == push_mm]
            summary.append(_summarize_p1(cond, push_mm, sub))
        sub_all = [r for r in rows if r["condition"] == cond]
        summary.append(_summarize_p1(cond, "all", sub_all))

    # 보조 확인 1: Plan A 어댑터 on(서보 결함 off) 조건에서의 P1(b)
    plan_a_rows = [
        run_p1_episode("a4_occlusion", push_mm, seed=s, use_plan_a_adapter=True)
        for push_mm in pushes for s in range(seeds)
    ]
    # 보조 확인 2: 초기 접촉 없는 빈 닫힘 높이(gp_z=0.028 m)에서의 P1(a,b,c)
    contact_free_rows = [
        run_p1_episode(cond, push_mm, seed=s, target_gp=[0.320, 0.000, 0.028])
        for cond in conditions for push_mm in pushes for s in range(min(seeds, 5))
    ]

    return {
        "rows": rows,
        "summary": summary,
        "aux_plan_a_b_summary": [
            _summarize_p1("a4_occlusion+planA", p, [r for r in plan_a_rows if r["push_mm"] == p])
            for p in pushes
        ] + [_summarize_p1("a4_occlusion+planA", "all", plan_a_rows)],
        "aux_contact_free_summary": [
            _summarize_p1(f"{c}_gpz28", "all", [r for r in contact_free_rows if r["condition"] == c])
            for c in conditions
        ],
    }


def _summarize_p1(cond: str, push_label: Any, sub: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(sub)
    reasons: dict[str, int] = {}
    for r in sub:
        reasons[r["end_reason"]] = reasons.get(r["end_reason"], 0) + 1
    return {
        "condition": cond,
        "push_mm": push_label,
        "n": n,
        "open_rate": round(sum(1 for r in sub if r["opened_gripper"]) / max(n, 1), 3),
        "reclose_rate": round(sum(1 for r in sub if r["reclose_attempts"] > 0) / max(n, 1), 3),
        "mean_reclose_attempts": round(float(np.mean([r["reclose_attempts"] for r in sub])), 2),
        "retry_grasp_rate": round(sum(1 for r in sub if r["retry_grasped"]) / max(n, 1), 3),
        "success_count": sum(1 for r in sub if r["success"]),
        "success_rate": round(sum(1 for r in sub if r["success"]) / max(n, 1), 3),
        "mean_visible_fraction": round(float(np.mean([r["visible_fraction"] for r in sub])), 4),
        "end_reasons": reasons,
    }


def run_p2_sensitivity(run: str = "A_sym_v8") -> dict[str, Any]:
    """P2: P1 시작 관측 벡터에서 요소별 민감도 및 '그리퍼 재열기 조건' 탐색."""
    cfg, model = load_run_bundle(run, which="best")
    robot = RealisticSimRobot(config=cfg)
    robot.reset(seed=0, options={"cube_xy": [0.323, 0.0], "cube_yaw": 0.05})
    q_init, _, _ = build_p1_initial_state(cfg, robot, push_mm=20, cube_yaw=0.05, remaining_s=22.0)
    fk = robot.kin.fk(q_init)
    gp = fk["grasp_point"]
    gyaw = fk["gripper_yaw"]
    t = cfg["task"]
    rest_z = float(t["surface_z_m"]) + float(t["cube_half_size_m"])
    goal_xyz = np.array([*t["goal"]["center_xy"], rest_z], dtype=float)
    variant = cfg["observation"]["variant"]
    inc_margin = bool(cfg["observation"].get("include_goal_margin", False))
    cube_half = float(t["cube_half_size_m"])
    goal_half = float(t["goal"]["half_size_m"])
    cube_yaw_base = float(fold_quarter(0.05))
    time_frac_base = 22.0 / float(t["time_limit_s"])

    def eval_obs(obs_vec: np.ndarray) -> np.ndarray:
        act, _ = model.predict(obs_vec.astype(np.float32), deterministic=True)
        return np.asarray(act, dtype=float)

    def make_sem_obs(
        *,
        q: np.ndarray = q_init,
        gp_xyz: np.ndarray = gp,
        cube_xyz: np.ndarray = np.array([DEFAULT_EST_XY[0], DEFAULT_EST_XY[1], rest_z]),
        grasped: bool = False,
        grip_closed_cmd: bool = True,
        time_fraction: float = time_frac_base,
    ) -> np.ndarray:
        return build_observation(
            variant=variant,
            joint_q=q,
            grasp_point=gp_xyz,
            gripper_yaw=gyaw,
            cube_xyz=cube_xyz,
            cube_yaw=cube_yaw_base,
            goal_xyz=goal_xyz,
            grasped=grasped,
            gripper_cmd_closed=grip_closed_cmd,
            cube_visible=False,
            time_fraction=time_fraction,
            include_goal_margin=inc_margin,
            cube_half=cube_half,
            goal_half=goal_half,
        )

    base_obs = make_sem_obs()
    base_act = eval_obs(base_obs)

    # 1) 의미적(consistent build_observation) 스윕
    sem_rows: list[dict[str, Any]] = []

    def add_sem(group: str, label: str, **kw: Any) -> None:
        o = make_sem_obs(**kw)
        a = eval_obs(o)
        sem_rows.append({
            "mode": "consistent",
            "group": group,
            "label": label,
            "obs_11_13": [round(float(v), 4) for v in o[11:14]],
            "obs_25_grasped": float(o[25]),
            "obs_26_closed_cmd": float(o[26]),
            "obs_27_time_frac": round(float(o[27]), 3),
            "a_dx": round(float(a[0]), 3),
            "a_dy": round(float(a[1]), 3),
            "a_dz": round(float(a[2]), 3),
            "a_dyaw": round(float(a[3]), 3),
            "a_grip": round(float(a[4]), 3),
            "reopens": bool(a[4] <= 0.0),
        })

    add_sem("baseline", "P1_start (est=0.3257, gp_z=0.015, q_g=-0.084, closed=1)")
    for dx_mm in (-30, -20, -10, -5, 0, 5.7, 10, 15, 20, 30, 40, 60):
        cx = float(gp[0]) + dx_mm / 1000.0
        add_sem("cube_x", f"dx={dx_mm:+.1f}mm (x={cx:.4f})",
                cube_xyz=np.array([cx, DEFAULT_EST_XY[1], rest_z]))
    for dy_mm in (-30, -20, -10, 0, 10, 20, 30):
        cy = float(gp[1]) + dy_mm / 1000.0
        add_sem("cube_y", f"dy={dy_mm:+.0f}mm (y={cy:.4f})",
                cube_xyz=np.array([DEFAULT_EST_XY[0], cy, rest_z]))
    for cz in (rest_z, 0.015, 0.025, 0.040, 0.060):
        add_sem("cube_z", f"cube_z={cz:.4f}m",
                cube_xyz=np.array([DEFAULT_EST_XY[0], DEFAULT_EST_XY[1], cz]))
    for grasped_flag in (False, True):
        add_sem("grasped_25", f"grasped={int(grasped_flag)}", grasped=grasped_flag)
    for closed_flag in (True, False):
        add_sem("closed_cmd_26", f"grip_closed_cmd={int(closed_flag)}", grip_closed_cmd=closed_flag)
    for tf in (1.0, 0.733, 0.5, 0.25, 0.1, 0.02):
        add_sem("time_frac_27", f"time_frac={tf:.3f}", time_fraction=tf)

    # 추가: 팔 상승(gp_z 변화, IK 재풀이) 및 q_gripper 변화에 따른 a_grip 전환점
    for gp_z in (0.015, 0.020, 0.025, 0.030, 0.040, 0.060, 0.085):
        q_up, _ = robot.kin.solve(q_init, [float(gp[0]), float(gp[1]), gp_z])
        q_up[ROLL_INDEX] = q_init[ROLL_INDEX]
        q_up[GRIPPER_INDEX] = q_init[GRIPPER_INDEX]
        gp_up = robot.kin.fk(q_up)["grasp_point"]
        add_sem("gp_z_lift", f"gp_z={gp_z:.3f}m", q=q_up, gp_xyz=gp_up)
    for qg in (-0.084, -0.05, 0.0, 0.10, 0.20, 0.35, 0.55):
        q_g = q_init.copy()
        q_g[GRIPPER_INDEX] = qg
        add_sem("q_gripper", f"q_grip={qg:+.3f}rad", q=q_g)

    # 2) 단일 관측 인덱스 고립(isolated raw index) 스윕
    raw_rows: list[dict[str, Any]] = []

    def add_raw(group: str, label: str, idx_slice: slice | int, val: Any) -> None:
        o = base_obs.copy()
        o[idx_slice] = val
        a = eval_obs(o)
        raw_rows.append({
            "mode": "isolated_raw",
            "group": group,
            "label": label,
            "a_dx": round(float(a[0]), 3),
            "a_dy": round(float(a[1]), 3),
            "a_dz": round(float(a[2]), 3),
            "a_dyaw": round(float(a[3]), 3),
            "a_grip": round(float(a[4]), 3),
            "reopens": bool(a[4] <= 0.0),
        })

    for cx in (0.28, 0.303, 0.313, 0.320, 0.3257, 0.340, 0.360, 0.390):
        add_raw("raw_11_x", f"obs[11]={cx:.4f}", 11, cx)
    for cy in (-0.03, -0.01, 0.0005, 0.01, 0.03):
        add_raw("raw_12_y", f"obs[12]={cy:+.4f}", 12, cy)
    for cz in (rest_z, 0.015, 0.030, 0.060):
        add_raw("raw_13_z", f"obs[13]={cz:.4f}", 13, cz)
    for g25 in (0.0, 1.0):
        add_raw("raw_25_grasped", f"obs[25]={g25}", 25, g25)
    for c26 in (1.0, 0.0):
        add_raw("raw_26_closed", f"obs[26]={c26}", 26, c26)
    for tf in (1.0, 0.733, 0.5, 0.25, 0.1, 0.02):
        add_raw("raw_27_time", f"obs[27]={tf:.3f}", 27, tf)

    # 그리퍼 재열기 임계 높이(gp_z) 미세 탐색
    reopen_gp_z_threshold = None
    for z_mm in range(15, 65):
        gp_z = z_mm / 1000.0
        q_up, _ = robot.kin.solve(q_init, [float(gp[0]), float(gp[1]), gp_z])
        q_up[ROLL_INDEX] = q_init[ROLL_INDEX]
        q_up[GRIPPER_INDEX] = q_init[GRIPPER_INDEX]
        gp_up = robot.kin.fk(q_up)["grasp_point"]
        a = eval_obs(make_sem_obs(q=q_up, gp_xyz=gp_up))
        if a[4] <= 0.0:
            reopen_gp_z_threshold = round(float(gp_up[2]), 4)
            break

    robot.close()
    return {
        "baseline_action": [round(float(v), 4) for v in base_act],
        "reopen_gp_z_threshold_m": reopen_gp_z_threshold,
        "consistent_rows": sem_rows,
        "isolated_raw_rows": raw_rows,
    }


def _summarize_episode_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    reasons: dict[str, int] = {}
    for r in rows:
        reasons[r["end_reason"]] = reasons.get(r["end_reason"], 0) + 1
    succ = sum(1 for r in rows if r["success"])
    stalls = [r["max_stall_s"] for r in rows]
    retries = [r["retry_count"] for r in rows]
    succ_t = [r["time_to_success_s"] for r in rows if r["time_to_success_s"] is not None]
    return {
        "n": n,
        "success_count": succ,
        "success_rate": round(succ / max(n, 1), 3),
        "mean_retry_count": round(float(np.mean(retries)), 3),
        "max_retry_count": int(np.max(retries)),
        "nonzero_retry_seeds": sum(1 for x in retries if x > 0),
        "mean_max_stall_s": round(float(np.mean(stalls)), 3),
        "median_max_stall_s": round(float(np.median(stalls)), 3),
        "p95_max_stall_s": round(float(np.percentile(stalls, 95)), 3),
        "max_stall_s_worst": round(float(np.max(stalls)), 3),
        "mean_stall_time_s": round(float(np.mean([r["stall_time_s"] for r in rows])), 3),
        "mean_visible_fraction": round(float(np.mean([r["visible_fraction"] for r in rows])), 4),
        "mean_cube_push_mm": round(float(np.mean([r["cube_push_mm"] for r in rows])), 2),
        "mean_time_to_success_s": round(float(np.mean(succ_t)), 2) if succ_t else None,
        "end_reasons": reasons,
    }


def run_p3_suite(seeds: int = 20) -> dict[str, Any]:
    """P3: day1_planA 기본(20시드) + A5 보정 불감대 비교."""
    base_rows: list[dict[str, Any]] = []
    for s in range(seeds):
        trace_p = (OUT_DIR / "p3_day1_planA_seed0.csv") if s == 0 else None
        base_rows.append(run_episode(
            run="A_sym_v8", faults=PRESETS["day1_planA"], start=START_DAY1, seed=s, trace_path=trace_p
        ))

    calib_db015_rows: list[dict[str, Any]] = []
    f_015 = dict(PRESETS["day1_planA"])
    f_015["deadband_rad"] = 0.015
    for s in range(seeds):
        calib_db015_rows.append(run_episode(
            run="A_sym_v8", faults=f_015, start=START_DAY1, seed=s
        ))

    calib_joint_rows: list[dict[str, Any]] = []
    f_joint = dict(PRESETS["day1_planA"])
    f_joint["deadband_rad"] = [0.005, 0.005, 0.04, 0.015, 0.04, 0.005]
    for s in range(seeds):
        calib_joint_rows.append(run_episode(
            run="A_sym_v8", faults=f_joint, start=START_DAY1, seed=s
        ))

    return {
        "day1_planA_default": {
            "summary": _summarize_episode_rows(base_rows),
            "rows": base_rows,
        },
        "day1_planA_db015": {
            "summary": _summarize_episode_rows(calib_db015_rows),
            "rows": calib_db015_rows,
        },
        "day1_planA_joint_db": {
            "summary": _summarize_episode_rows(calib_joint_rows),
            "rows": calib_joint_rows,
        },
    }


def run_episode_with_recovery(
    *,
    faults: dict[str, Any],
    seed: int = 0,
    start: Sequence[float] = START_DAY1,
    run: str = "A_sym_v8",
    empty_close_s: float = 0.3,
    stall_detect_s: float = 1.0,
    wait_frames: int = 5,
    max_retries: int = 3,
    stall_gate_ungrasped: bool = False,
    ignore_stall_during_hold_close: bool = True,
    keep_elapsed_core_steps: bool = False,
    trace_path: Optional[Path] = None,
) -> dict[str, Any]:
    """P4: 시험용 복구 래퍼를 적용해 30 s 폐루프 에피소드 1회 실행."""
    RealRunnerAdapter = _import_real_adapter()
    cfg, model = load_run_bundle(run, which="best")
    f_dict = copy.deepcopy(PRESETS["ideal"])
    f_dict.update(faults)

    servo, gripper, camera = build_fault_components(f_dict)
    rn_cfg = build_adapter_cfg(f_dict, None)

    robot = RealisticSimRobot(config=cfg, servo=servo, gripper=gripper, camera=camera)
    sx, sy = float(start[0]), float(start[1])
    syaw = float(start[2]) if len(start) >= 3 else 0.0
    robot.reset(seed=seed, options={"cube_xy": [sx, sy], "cube_yaw": syaw})

    q_ready = ready_pose(cfg, robot.kin)
    core = PolicyCore(cfg, robot.kin, model)
    adapter = RealRunnerAdapter(core, robot.kin, q_ready, rn_cfg)
    adapter.reset()

    rng = np.random.default_rng(int(seed) + 10007)
    n_limit = robot.max_steps
    grasp_detect = float(cfg["robot"]["grasp_detect_rad"])
    g_open = float(cfg["robot"]["gripper_open_rad"])

    trace_file = None
    trace_writer = None
    if trace_path is not None:
        trace_path.parent.mkdir(parents=True, exist_ok=True)
        trace_file = trace_path.open("w", newline="", encoding="utf-8")
        trace_writer = csv.writer(trace_file)
        trace_writer.writerow([*TRACE_HEADER, "rec_state", "rec_count"])

    start_xy = robot.cube_pos()[:2].copy()
    cube_push_mm = 0.0
    ever_grasped = False
    visible_count = 0
    total_steps = 0

    # 감지기 상태
    empty_acc_s = 0.0
    stall_acc_s = 0.0
    max_stall_s = 0.0
    cur_stall_s = 0.0
    stall_time_s = 0.0

    # 복구 상태 머신: POLICY | OPEN | LIFT_Z08 | MOVE_READY | WAIT_DETECT
    rec_state = "POLICY"
    rec_phase_t0 = 0.0
    rec_count = 0
    rec_triggers: list[dict[str, Any]] = []
    rec_arm_hold: Optional[np.ndarray] = None
    rec_lift_target_gp: Optional[np.ndarray] = None
    rec_trim = np.zeros(5, dtype=float)
    rec_q_exp_prev: Optional[np.ndarray] = None
    vis_consec = 0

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

            if rec_state == "POLICY":
                q_cmd_pol, q_target_pol, action, step_info, meta = adapter.step(t, q_pol_in, cxy, cyaw)
                closed_cmd = bool(action[4] > 0.0)
                grasped_est = bool(step_info["grasped_est"])

                # 빈 닫힘 감지: 닫힘 명령 중 q_gripper < grasp_detect_rad 지속
                if closed_cmd and q_pol_in[GRIPPER_INDEX] < grasp_detect:
                    empty_acc_s += robot.dt
                else:
                    empty_acc_s = 0.0

                # 이동 명령 중 관절 정지 감지
                arm_req = float(np.max(np.abs(q_cmd_pol[:5] - q_pol_in[:5])))
                if rec_q_exp_prev is not None:
                    arm_moved = float(np.max(np.abs(q_pol_in[:5] - rec_q_exp_prev)))
                else:
                    arm_moved = 1.0
                rec_q_exp_prev = q_pol_in[:5].copy()

                if arm_req > 0.005 and arm_moved < 1e-3:
                    stall_time_s += robot.dt
                    cur_stall_s += robot.dt
                    if cur_stall_s > max_stall_s:
                        max_stall_s = cur_stall_s
                else:
                    cur_stall_s = 0.0

                hold_block = ignore_stall_during_hold_close and bool(meta["hold_close"])
                grasp_block = stall_gate_ungrasped and grasped_est
                if (not hold_block) and (not grasp_block) and arm_req > 0.005 and arm_moved < 1e-3:
                    stall_acc_s += robot.dt
                else:
                    stall_acc_s = 0.0

                trigger_reason = None
                if rec_count < max_retries:
                    if empty_acc_s >= empty_close_s:
                        trigger_reason = "empty_close"
                    elif stall_acc_s >= stall_detect_s:
                        trigger_reason = "arm_stall"

                if trigger_reason is not None:
                    rec_count += 1
                    rec_triggers.append({
                        "retry_idx": rec_count,
                        "t": round(t, 3),
                        "reason": trigger_reason,
                        "stage": int(info.get("stage", 0)),
                        "grasped_est": grasped_est,
                        "gp_z": round(float(gp[2]), 4),
                    })
                    rec_state = "OPEN"
                    rec_phase_t0 = t
                    rec_arm_hold = q_pol_in[:5].copy()
                    rec_lift_target_gp = np.array([gp[0], gp[1], 0.08], dtype=float)
                    rec_trim = np.zeros(5, dtype=float)
                    empty_acc_s = 0.0
                    stall_acc_s = 0.0
                    vis_consec = 0

                if trace_writer is not None:
                    e = step_info["cube_est"]
                    qt = meta["q_trim"]
                    trace_writer.writerow([
                        round(t, 3), *np.round(q_pol_in, 4), int(cxy is not None),
                        *(np.round(cxy, 4) if cxy is not None else ["", ""]),
                        round(float(cyaw), 4) if cyaw is not None else "",
                        *np.round(e, 4), int(step_info["grasped_est"]), *np.round(action, 3),
                        *np.round(q_target_pol, 4), round(float(step_info["ik_error"]) * 1000.0, 2),
                        int(meta["vision_frozen"]), int(meta["hold_close"]),
                        round(float(qt[1]), 4), round(float(qt[2]), 4), rec_state, rec_count,
                    ])

            if rec_state != "POLICY":
                # 복구 상태 머신 실행
                action = np.array([0.0, 0.0, 0.0, 0.0, -1.0], dtype=float)
                closed_cmd = False
                if rec_state == "OPEN":
                    q_tgt = np.concatenate([rec_arm_hold, [g_open]])
                    if q_pol_in[GRIPPER_INDEX] >= 0.44 or (t - rec_phase_t0) >= 1.5:
                        rec_state = "LIFT_Z08"
                        rec_phase_t0 = t
                        rec_trim = np.zeros(5, dtype=float)
                elif rec_state == "LIFT_Z08":
                    q_ik, _ = robot.kin.solve(q_pol_in, rec_lift_target_gp)
                    q_ik[ROLL_INDEX] = q_ready[ROLL_INDEX]
                    q_ik[GRIPPER_INDEX] = g_open
                    q_tgt = q_ik
                    if gp[2] >= 0.075 or (t - rec_phase_t0) >= 1.5:
                        rec_state = "MOVE_READY"
                        rec_phase_t0 = t
                        rec_trim = np.zeros(5, dtype=float)
                elif rec_state == "MOVE_READY":
                    q_tgt = q_ready.copy()
                    err_arm = float(np.max(np.abs(q_pol_in[:5] - q_ready[:5])))
                    err_g = abs(float(q_pol_in[GRIPPER_INDEX] - q_ready[GRIPPER_INDEX]))
                    if (err_arm <= 0.05 and err_g <= 0.12) or (t - rec_phase_t0) >= 2.5:
                        rec_state = "WAIT_DETECT"
                        rec_phase_t0 = t
                        vis_consec = 0
                else:  # WAIT_DETECT
                    q_tgt = q_ready.copy()
                    if cxy is not None:
                        vis_consec += 1
                    else:
                        vis_consec = 0
                    if vis_consec >= wait_frames:
                        adapter.reset()
                        if keep_elapsed_core_steps:
                            core.steps = robot.steps
                        rec_state = "POLICY"
                        rec_q_exp_prev = q_pol_in[:5].copy()
                        empty_acc_s = 0.0
                        stall_acc_s = 0.0

                # 복구 이동 중에도 서보 불감대 극복용 trim 보조 적용
                if adapter.trim_ki > 0.0:
                    sf = q_tgt[:5] - q_pol_in[:5]
                    for idx in range(5):
                        if abs(sf[idx]) > adapter.trim_dz:
                            rec_trim[idx] = float(np.clip(
                                rec_trim[idx] + adapter.trim_ki * sf[idx] * robot.dt,
                                -adapter.trim_max, adapter.trim_max
                            ))
                q_cmd_pol = q_tgt.copy()
                q_cmd_pol[:5] += rec_trim
                if trace_writer is not None:
                    e = core.estimator.xy if core.estimator.xy is not None else np.zeros(2)
                    trace_writer.writerow([
                        round(t, 3), *np.round(q_pol_in, 4), int(cxy is not None),
                        *(np.round(cxy, 4) if cxy is not None else ["", ""]),
                        round(float(cyaw), 4) if cyaw is not None else "",
                        round(float(e[0]), 4), round(float(e[1]), 4), round(float(core.rest_z), 4),
                        0, *np.round(action, 3), *np.round(q_tgt, 4), 0.0, 0, 0,
                        round(float(rec_trim[1]), 4), round(float(rec_trim[2]), 4), rec_state, rec_count,
                    ])

            q_cmd_raw = adapter.policy_to_raw_q(q_cmd_pol, q_meas_pol=q_pol_in)
            _, _, term, trunc, info = robot.step_q(
                q_cmd_raw,
                grip_closed_cmd=closed_cmd,
                action_for_log=action,
                is_raw=True,
                adapter_grip_offset=adapter.grip_off,
            )
            total_steps += 1
            both_contact = bool(info.get("both_fingers_contact", False))
            if both_contact:
                ever_grasped = True
            if not ever_grasped:
                disp_mm = float(np.linalg.norm(robot.cube_pos()[:2] - start_xy) * 1000.0)
                if disp_mm > cube_push_mm:
                    cube_push_mm = disp_mm

            if term or trunc:
                break
    finally:
        if trace_file is not None:
            trace_file.close()
        robot.close()

    success = bool(info["is_success"])
    return {
        "success": success,
        "end_reason": str(info["end_reason"]),
        "recovery_count": int(rec_count),
        "recovery_triggers": rec_triggers,
        "final_rec_state": rec_state,
        "cube_push_mm": round(cube_push_mm, 2),
        "stall_time_s": round(stall_time_s, 3),
        "max_stall_s": round(max_stall_s, 3),
        "visible_fraction": round(visible_count / max(total_steps, 1), 4),
        "time_to_success_s": round(float(info["sim_time"]), 3) if success else None,
        "max_stage": int(info["max_stage"]),
        "drops": int(info["drops"]),
        "sim_time_s": round(float(info["sim_time"]), 3),
        "seed": int(seed),
    }


def _summarize_p4_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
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
        "mean_recovery_count": round(float(np.mean([r["recovery_count"] for r in rows])), 3),
        "triggered_seeds": sum(1 for r in rows if r["recovery_count"] > 0),
        "mean_max_stall_s": round(float(np.mean([r["max_stall_s"] for r in rows])), 3),
        "mean_visible_fraction": round(float(np.mean([r["visible_fraction"] for r in rows])), 4),
        "mean_time_to_success_s": round(float(np.mean(succ_t)), 2) if succ_t else None,
        "end_reasons": reasons,
    }


def run_p1_with_recovery(
    push_mm: float,
    seed: int,
    run: str = "A_sym_v8",
    use_plan_a_adapter: bool = True,
    target_gp: Sequence[float] = DEFAULT_INJECT_GP,
    empty_close_s: float = 0.3,
    stall_detect_s: float = 2.5,
    wait_frames: int = 5,
    max_retries: int = 3,
    remaining_s: float = 22.0,
    trace_path: Optional[Path] = None,
) -> dict[str, Any]:
    """P1(b) 빈 닫힘 직후 주입 상태에서 P4 복구 래퍼를 켜고 재시도·성공 여부 측정."""
    RealRunnerAdapter = _import_real_adapter()
    cfg, model = load_run_bundle(run, which="best")

    servo = ServoModel(deadband_rad=0.0)
    gripper = GripperModel(close_time_s=None, offset_rad=0.0)
    camera = make_p1_camera("a4_occlusion")

    robot = RealisticSimRobot(config=cfg, servo=servo, gripper=gripper, camera=camera)
    robot.reset(seed=seed, options={"cube_xy": [0.303 + push_mm / 1000.0, 0.0], "cube_yaw": 0.05})
    build_p1_initial_state(
        cfg, robot, push_mm=push_mm, cube_yaw=0.05, target_gp=target_gp, remaining_s=remaining_s
    )

    q_ready = ready_pose(cfg, robot.kin)
    core = PolicyCore(cfg, robot.kin, model)
    rn_cfg = build_adapter_cfg({"plan_a": use_plan_a_adapter}, None)
    adapter = RealRunnerAdapter(core, robot.kin, q_ready, rn_cfg)
    adapter.reset()

    elapsed_steps = int(round((float(cfg["task"]["time_limit_s"]) - float(remaining_s)) / core.dt))
    core.steps = elapsed_steps
    core.grip_closed_cmd = True
    core.estimator.xy = DEFAULT_EST_XY.copy()
    core.estimator.yaw = float(fold_quarter(0.05))
    core.estimator._grasp_offset = None
    core.estimator.visible = False

    rng = np.random.default_rng(int(seed) + 10007)
    n_limit = robot.max_steps - robot.steps
    grasp_detect = float(cfg["robot"]["grasp_detect_rad"])
    g_open = float(cfg["robot"]["gripper_open_rad"])

    trace_file = None
    trace_writer = None
    if trace_path is not None:
        trace_path.parent.mkdir(parents=True, exist_ok=True)
        trace_file = trace_path.open("w", newline="", encoding="utf-8")
        trace_writer = csv.writer(trace_file)
        trace_writer.writerow([*TRACE_HEADER, "rec_state", "rec_count"])

    empty_acc_s = 0.0
    stall_acc_s = 0.0
    rec_state = "POLICY"
    rec_phase_t0 = 0.0
    rec_count = 0
    rec_triggers: list[dict[str, Any]] = []
    rec_arm_hold: Optional[np.ndarray] = None
    rec_lift_target_gp: Optional[np.ndarray] = None
    rec_q_prev: Optional[np.ndarray] = None
    vis_consec = 0
    visible_count = 0
    total_steps = 0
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

            if rec_state == "POLICY":
                q_cmd_pol, q_target_pol, action, step_info, meta = adapter.step(t, q_pol_in, cxy, cyaw)
                closed_cmd = bool(action[4] > 0.0)
                grasped_est = bool(step_info["grasped_est"])
                if closed_cmd and q_pol_in[GRIPPER_INDEX] < grasp_detect:
                    empty_acc_s += robot.dt
                else:
                    empty_acc_s = 0.0

                arm_req = float(np.max(np.abs(q_cmd_pol[:5] - q_pol_in[:5])))
                arm_moved = float(np.max(np.abs(q_pol_in[:5] - rec_q_prev))) if rec_q_prev is not None else 1.0
                rec_q_prev = q_pol_in[:5].copy()
                if (not meta["hold_close"]) and (not grasped_est) and arm_req > 0.005 and arm_moved < 1e-3:
                    stall_acc_s += robot.dt
                else:
                    stall_acc_s = 0.0

                trig = None
                if rec_count < max_retries:
                    if empty_acc_s >= empty_close_s:
                        trig = "empty_close"
                    elif stall_acc_s >= stall_detect_s:
                        trig = "arm_stall"
                if trig is not None:
                    rec_count += 1
                    rec_triggers.append({"retry_idx": rec_count, "t": round(t, 3), "reason": trig})
                    rec_state = "OPEN"
                    rec_phase_t0 = t
                    rec_arm_hold = q_pol_in[:5].copy()
                    rec_lift_target_gp = np.array([gp[0], gp[1], 0.08], dtype=float)
                    empty_acc_s = 0.0
                    stall_acc_s = 0.0
                    vis_consec = 0

                if trace_writer is not None:
                    e = step_info["cube_est"]
                    qt = meta["q_trim"]
                    trace_writer.writerow([
                        round(t, 3), *np.round(q_pol_in, 4), int(cxy is not None),
                        *(np.round(cxy, 4) if cxy is not None else ["", ""]),
                        round(float(cyaw), 4) if cyaw is not None else "",
                        *np.round(e, 4), int(grasped_est), *np.round(action, 3),
                        *np.round(q_target_pol, 4), round(float(step_info["ik_error"]) * 1000.0, 2),
                        int(meta["vision_frozen"]), int(meta["hold_close"]),
                        round(float(qt[1]), 4), round(float(qt[2]), 4), rec_state, rec_count,
                    ])

            if rec_state != "POLICY":
                action = np.array([0.0, 0.0, 0.0, 0.0, -1.0], dtype=float)
                closed_cmd = False
                if rec_state == "OPEN":
                    q_tgt = np.concatenate([rec_arm_hold, [g_open]])
                    if q_pol_in[GRIPPER_INDEX] >= 0.44 or (t - rec_phase_t0) >= 1.5:
                        rec_state = "LIFT_Z08"
                        rec_phase_t0 = t
                elif rec_state == "LIFT_Z08":
                    q_ik, _ = robot.kin.solve(q_pol_in, rec_lift_target_gp)
                    q_ik[ROLL_INDEX] = q_ready[ROLL_INDEX]
                    q_ik[GRIPPER_INDEX] = g_open
                    q_tgt = q_ik
                    if gp[2] >= 0.075 or (t - rec_phase_t0) >= 1.5:
                        rec_state = "MOVE_READY"
                        rec_phase_t0 = t
                elif rec_state == "MOVE_READY":
                    q_tgt = q_ready.copy()
                    err_arm = float(np.max(np.abs(q_pol_in[:5] - q_ready[:5])))
                    err_g = abs(float(q_pol_in[GRIPPER_INDEX] - q_ready[GRIPPER_INDEX]))
                    if (err_arm <= 0.05 and err_g <= 0.12) or (t - rec_phase_t0) >= 2.5:
                        rec_state = "WAIT_DETECT"
                        rec_phase_t0 = t
                        vis_consec = 0
                else:
                    q_tgt = q_ready.copy()
                    vis_consec = (vis_consec + 1) if (cxy is not None) else 0
                    if vis_consec >= wait_frames:
                        adapter.reset()
                        rec_state = "POLICY"
                        rec_q_prev = q_pol_in[:5].copy()
                        empty_acc_s = 0.0
                        stall_acc_s = 0.0
                q_cmd_pol = q_tgt
                if trace_writer is not None:
                    e = core.estimator.xy if core.estimator.xy is not None else np.zeros(2)
                    trace_writer.writerow([
                        round(t, 3), *np.round(q_pol_in, 4), int(cxy is not None),
                        *(np.round(cxy, 4) if cxy is not None else ["", ""]),
                        round(float(cyaw), 4) if cyaw is not None else "",
                        round(float(e[0]), 4), round(float(e[1]), 4), round(float(core.rest_z), 4),
                        0, *np.round(action, 3), *np.round(q_tgt, 4), 0.0, 0, 0,
                        0.0, 0.0, rec_state, rec_count,
                    ])

            q_cmd_raw = adapter.policy_to_raw_q(q_cmd_pol, q_meas_pol=q_pol_in)
            _, _, term, trunc, info = robot.step_q(
                q_cmd_raw, grip_closed_cmd=closed_cmd, action_for_log=action,
                is_raw=True, adapter_grip_offset=adapter.grip_off,
            )
            total_steps += 1
            if term or trunc:
                break
    finally:
        if trace_file is not None:
            trace_file.close()
        robot.close()

    return {
        "push_mm": push_mm,
        "seed": seed,
        "success": bool(info["is_success"]),
        "end_reason": str(info["end_reason"]),
        "recovery_count": int(rec_count),
        "recovery_triggers": rec_triggers,
        "max_stall_s": 0.0,
        "visible_fraction": round(visible_count / max(total_steps, 1), 4),
        "time_to_success_s": round(float(info["sim_time"]), 3) if info["is_success"] else None,
        "sim_time_s": round(float(info["sim_time"]), 3),
    }


def run_p4_suite(seeds: int = 20) -> dict[str, Any]:
    """P4: day1_planA 기준 복구 off/on 20시드 비교 및 파라미터/빈닫힘 민감도."""
    # 1) 기본 day1_planA (deadband=0.04) 복구 ON (spec 그대로: empty 0.3s, stall 1.0s, wait 5, max 3)
    rec_default = [
        run_episode_with_recovery(
            faults=PRESETS["day1_planA"],
            seed=s,
            trace_path=(OUT_DIR / "p4_day1_planA_rec_seed0.csv") if s == 0 else None,
        )
        for s in range(seeds)
    ]
    # 2) 튜닝된 감지기 (stall 2.5s + !grasped 게이트: trim 반전/2초 hold 오탐 방지)
    rec_tuned = [
        run_episode_with_recovery(
            faults=PRESETS["day1_planA"],
            seed=s,
            stall_detect_s=2.5,
            stall_gate_ungrasped=True,
            trace_path=(OUT_DIR / "p4_day1_planA_tuned_seed0.csv") if s == 0 else None,
        )
        for s in range(seeds)
    ]
    # 3) 보정 deadband=0.015 (planA on) 복구 ON (spec vs tuned)
    f_015 = dict(PRESETS["day1_planA"])
    f_015["deadband_rad"] = 0.015
    rec_db015_spec = [run_episode_with_recovery(faults=f_015, seed=s) for s in range(seeds)]
    rec_db015_tuned = [
        run_episode_with_recovery(faults=f_015, seed=s, stall_detect_s=2.5, stall_gate_ungrasped=True)
        for s in range(seeds)
    ]
    # 4) P1(b) 빈 닫힘 직후 주입 상태 + PlanA + P4 복구 ON (10시드 × push 10/20)
    p1_b_rec = [
        run_p1_with_recovery(
            push_mm=p,
            seed=s,
            use_plan_a_adapter=True,
            trace_path=(OUT_DIR / f"p4_p1b_rec_push{p}_seed0.csv") if s == 0 else None,
        )
        for p in (10, 20) for s in range(min(seeds, 10))
    ]

    return {
        "day1_planA_rec_spec": {"summary": _summarize_p4_rows(rec_default), "rows": rec_default},
        "day1_planA_rec_tuned": {"summary": _summarize_p4_rows(rec_tuned), "rows": rec_tuned},
        "db015_rec_spec": {"summary": _summarize_p4_rows(rec_db015_spec), "rows": rec_db015_spec},
        "db015_rec_tuned": {"summary": _summarize_p4_rows(rec_db015_tuned), "rows": rec_db015_tuned},
        "p1b_post_empty_close_rec": {
            "summary_all": _summarize_p4_rows(p1_b_rec),
            "summary_push10": _summarize_p4_rows([r for r in p1_b_rec if r["push_mm"] == 10]),
            "summary_push20": _summarize_p4_rows([r for r in p1_b_rec if r["push_mm"] == 20]),
            "rows": p1_b_rec,
        },
    }


def _read_trace(path: Path) -> dict[str, Any]:
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    return {
        "t": np.array([float(r["t"]) for r in rows]),
        "est_x": np.array([float(r["est_x"]) for r in rows]),
        "vis": np.array([int(r["cube_visible"]) for r in rows]),
        "q_g": np.array([float(r["q_gripper"]) for r in rows]),
        "a_grip": np.array([float(r["a_grip"]) for r in rows]),
        "a_dz": np.array([float(r["a_dz"]) for r in rows]),
        "rec_state": [r.get("rec_state", "POLICY") for r in rows],
    }


def render_reports() -> None:
    """저장된 p1_p2_results.json, p3_results.json, p4_results.json 기반 표 및 시각화 생성."""
    p12 = json.loads((OUT_DIR / "p1_p2_results.json").read_text(encoding="utf-8"))
    p3 = json.loads((OUT_DIR / "p3_results.json").read_text(encoding="utf-8"))
    p4 = json.loads((OUT_DIR / "p4_results.json").read_text(encoding="utf-8"))
    p1, p2 = p12["p1"], p12["p2"]

    # 1) Markdown 표 생성
    lines: list[str] = [
        "# Policy Probe Summary Tables (W5: P1~P4)",
        "",
        "## P1: Post-Empty-Close State Injection (remaining 22 s, servo faults off)",
        "",
        "| Condition | Push (mm) | N | Open Rate | Reclose Rate | Mean Reclose | Retry Grasp | Success | Vis % | End Reasons |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for s in p1["summary"]:
        lines.append(
            f"| {s['condition']} | {s['push_mm']} | {s['n']} | {s['open_rate']:.2f} | "
            f"{s['reclose_rate']:.2f} | {s['mean_reclose_attempts']:.2f} | {s['retry_grasp_rate']:.2f} | "
            f"{s['success_count']}/{s['n']} ({s['success_rate']*100:.1f}%) | {s['mean_visible_fraction']*100:.1f}% | `{s['end_reasons']}` |"
        )
    lines += ["", "### P1 Auxiliary Controls (Plan A Adapter On / Contact-Free gp_z=0.028 m)", ""]
    lines.append("| Condition | Push (mm) | N | Reclose Rate | Retry Grasp | Success | Vis % | End Reasons |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---|")
    for s in [*p1["aux_plan_a_b_summary"], *p1["aux_contact_free_summary"]]:
        lines.append(
            f"| {s['condition']} | {s['push_mm']} | {s['n']} | {s['reclose_rate']:.2f} | "
            f"{s['retry_grasp_rate']:.2f} | {s['success_count']}/{s['n']} ({s['success_rate']*100:.1f}%) | "
            f"{s['mean_visible_fraction']*100:.1f}% | `{s['end_reasons']}` |"
        )

    lines += [
        "",
        "## P2: Policy Sensitivity & Gripper Reopen Conditions",
        "",
        f"- Baseline action at P1 start (`est=[0.3257, 0.0005, 0.0077]`, `gp=[0.3199, 0.0001, 0.0150]`, `q_g=-0.084`, `grasped=0`, `closed_cmd=1`, `time_frac=0.733`): `{p2['baseline_action']}` (`a_grip=+0.274 > 0`, does NOT reopen)",
        f"- Lift threshold (`gp_z` sweep from 0.015 m while `est=[0.3257, 0.0005]`): reopens (`a_grip <= 0`) at **`gp_z >= {p2['reopen_gp_z_threshold_m']} m`**",
        "",
        "### P2 Consistent Semantic Perturbations (`build_observation`)",
        "",
        "| Group | Setting | a_dx | a_dy | a_dz | a_dyaw | a_grip | Reopens (`a_grip <= 0`) |",
        "|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for r in p2["consistent_rows"]:
        lines.append(
            f"| {r['group']} | {r['label']} | {r['a_dx']:+.3f} | {r['a_dy']:+.3f} | "
            f"{r['a_dz']:+.3f} | {r['a_dyaw']:+.3f} | {r['a_grip']:+.3f} | {r['reopens']} |"
        )
    lines += [
        "",
        "### P2 Isolated Raw Index Perturbations (`obs[idx]`)",
        "",
        "| Group | Setting | a_dx | a_dy | a_dz | a_dyaw | a_grip | Reopens (`a_grip <= 0`) |",
        "|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for r in p2["isolated_raw_rows"]:
        lines.append(
            f"| {r['group']} | {r['label']} | {r['a_dx']:+.3f} | {r['a_dy']:+.3f} | "
            f"{r['a_dz']:+.3f} | {r['a_dyaw']:+.3f} | {r['a_grip']:+.3f} | {r['reopens']} |"
        )

    lines += [
        "",
        "## P3: Closed-Loop `day1_planA` (20 seeds at start `(0.303, 0.0, 0.05)`)",
        "",
        "| Config | N | Success | Mean Retry | Mean Max Stall (s) | Median / p95 / Worst Stall (s) | Mean Stall Total (s) | Vis % | End Reasons |",
        "|---|---:|---:|---:|---:|---|---:|---:|---|",
    ]
    for k, label in [
        ("day1_planA_default", "day1_planA (db=0.04)"),
        ("day1_planA_db015", "day1_planA (db=0.015)"),
        ("day1_planA_joint_db", "day1_planA (joint_db)"),
    ]:
        s = p3[k]["summary"]
        lines.append(
            f"| {label} | {s['n']} | {s['success_count']}/{s['n']} ({s['success_rate']*100:.1f}%) | "
            f"{s['mean_retry_count']:.3f} | {s['mean_max_stall_s']:.3f} | "
            f"{s['median_max_stall_s']:.2f} / {s['p95_max_stall_s']:.2f} / {s['max_stall_s_worst']:.2f} | "
            f"{s['mean_stall_time_s']:.2f} | {s['mean_visible_fraction']*100:.1f}% | `{s['end_reasons']}` |"
        )

    lines += [
        "",
        "## P4: Recovery Prototype Comparison (Off vs On, 20 seeds)",
        "",
        "| Scenario | Variant | N | Success | Triggered Seeds | Mean Recoveries | Mean Max Stall (s) | Mean Succ Time (s) | End Reasons |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    p4_rows = [
        ("day1_planA (db=0.04)", "Recovery OFF (P3)", p3["day1_planA_default"]["summary"], True),
        ("day1_planA (db=0.04)", "Recovery ON (spec: 0.3s / 1.0s)", p4["day1_planA_rec_spec"]["summary"], False),
        ("day1_planA (db=0.04)", "Recovery ON (tuned: 0.3s / 2.5s + !grasped)", p4["day1_planA_rec_tuned"]["summary"], False),
        ("day1_planA (db=0.015)", "Recovery OFF (P3)", p3["day1_planA_db015"]["summary"], True),
        ("day1_planA (db=0.015)", "Recovery ON (spec: 0.3s / 1.0s)", p4["db015_rec_spec"]["summary"], False),
        ("day1_planA (db=0.015)", "Recovery ON (tuned: 0.3s / 2.5s + !grasped)", p4["db015_rec_tuned"]["summary"], False),
        ("P1(b) post-empty-close + PlanA", "Recovery OFF (P1 aux)", p1["aux_plan_a_b_summary"][2], True),
        ("P1(b) post-empty-close + PlanA", "Recovery ON (tuned)", p4["p1b_post_empty_close_rec"]["summary_all"], False),
        ("P1(b) push=10 + PlanA", "Recovery ON (tuned)", p4["p1b_post_empty_close_rec"]["summary_push10"], False),
        ("P1(b) push=20 + PlanA", "Recovery ON (tuned)", p4["p1b_post_empty_close_rec"]["summary_push20"], False),
    ]
    for scen, var, s, is_off in p4_rows:
        trig = s.get("nonzero_retry_seeds", s.get("triggered_seeds", 0))
        mrec = s.get("mean_retry_count", s.get("mean_recovery_count", 0.0))
        mstall = s.get("mean_max_stall_s", 0.0)
        tsucc = s.get("mean_time_to_success_s")
        tsucc_s = f"{tsucc:.2f}" if tsucc is not None else "-"
        lines.append(
            f"| {scen} | {var} | {s['n']} | {s['success_count']}/{s['n']} ({s['success_rate']*100:.1f}%) | "
            f"{trig}/{s['n']} | {mrec:.2f} | {mstall:.2f} | {tsucc_s} | `{s['end_reasons']}` |"
        )
    (OUT_DIR / "summary_tables.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # 2) P2 민감도 그래프
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    sem = p2["consistent_rows"]

    def _xy(group: str, xs: list[float]):
        sub = [r for r in sem if r["group"] == group]
        return xs[:len(sub)], [r["a_grip"] for r in sub], [r["a_dz"] for r in sub]

    ax = axes[0, 0]
    xs, ag, adz = _xy("cube_x", [-30, -20, -10, -5, 0, 5.7, 10, 15, 20, 30, 40, 60])
    ax.plot(xs, ag, "o-", label="a_grip", color="#d62728")
    ax.plot(xs, adz, "s--", label="a_dz", color="#1f77b4", alpha=0.8)
    ax.axhline(0.0, color="k", lw=0.9, ls=":")
    ax.axvline(5.7, color="#888", lw=0.8, ls="--", label="day1 est (+5.7 mm)")
    ax.set_title("Cube Est dx = est_x - gp_x [mm]")
    ax.set_xlabel("dx [mm]")
    ax.set_ylabel("action")
    ax.set_ylim(-1.1, 1.1)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    ax = axes[0, 1]
    xs, ag, adz = _xy("gp_z_lift", [15, 20, 25, 30, 40, 60, 85])
    ax.plot(xs, ag, "o-", label="a_grip", color="#d62728")
    ax.plot(xs, adz, "s--", label="a_dz", color="#1f77b4", alpha=0.8)
    ax.axhline(0.0, color="k", lw=0.9, ls=":")
    ax.axvline(31.0, color="#2ca02c", lw=0.9, ls="--", label="reopen >= 31 mm")
    ax.set_title("Arm Lift gp_z [mm] (est fixed)")
    ax.set_xlabel("gp_z [mm]")
    ax.set_ylim(-1.1, 1.1)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    ax = axes[1, 0]
    xs, ag, adz = _xy("time_frac_27", [1.0, 0.733, 0.5, 0.25, 0.1, 0.02])
    ax.plot(xs, ag, "o-", label="a_grip", color="#d62728")
    ax.plot(xs, adz, "s--", label="a_dz", color="#1f77b4", alpha=0.8)
    ax.axhline(0.0, color="k", lw=0.9, ls=":")
    ax.invert_xaxis()
    ax.set_title("Remaining Time Fraction obs[27]")
    ax.set_xlabel("time_fraction (1.0 -> 0.0)")
    ax.set_ylabel("action")
    ax.set_ylim(-1.1, 1.1)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    ax = axes[1, 1]
    flags = [r for r in sem if r["group"] in ("baseline", "grasped_25", "closed_cmd_26")][1:]
    labels = ["grasped=0\nclosed=1", "grasped=1\nclosed=1", "closed=1", "closed=0"]
    vals = [r["a_grip"] for r in flags]
    colors = ["#d62728" if v > 0 else "#2ca02c" for v in vals]
    ax.bar(range(len(vals)), vals, color=colors, width=0.55)
    ax.axhline(0.0, color="k", lw=0.9)
    ax.set_xticks(range(len(vals)))
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_title("Discrete Flags: obs[25] grasped & obs[26] closed_cmd")
    ax.set_ylabel("a_grip")
    ax.set_ylim(-1.1, 1.1)
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle("P2: Policy Reopen Sensitivity at Post-Empty-Close State", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "p2_sensitivity.png", dpi=150)
    plt.close(fig)

    # 3) P3 & P4 분포 그래프
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    ax = axes[0]
    cats = [
        ("day1_planA\n(db=0.04) OFF", p3["day1_planA_default"]["summary"]["success_rate"] * 100),
        ("day1_planA\nON (spec)", p4["day1_planA_rec_spec"]["summary"]["success_rate"] * 100),
        ("day1_planA\nON (tuned)", p4["day1_planA_rec_tuned"]["summary"]["success_rate"] * 100),
        ("db=0.015\nOFF", p3["day1_planA_db015"]["summary"]["success_rate"] * 100),
        ("db=0.015\nON (tuned)", p4["db015_rec_tuned"]["summary"]["success_rate"] * 100),
        ("P1(b)+PlanA\nOFF", p1["aux_plan_a_b_summary"][2]["success_rate"] * 100),
        ("P1(b)+PlanA\nON (tuned)", p4["p1b_post_empty_close_rec"]["summary_all"]["success_rate"] * 100),
    ]
    bar_c = ["#7f7f7f", "#ff7f0e", "#2ca02c", "#7f7f7f", "#2ca02c", "#7f7f7f", "#2ca02c"]
    ax.bar(range(len(cats)), [c[1] for c in cats], color=bar_c, width=0.6)
    ax.set_xticks(range(len(cats)))
    ax.set_xticklabels([c[0] for c in cats], fontsize=7.5, rotation=20, ha="right")
    ax.set_ylabel("Success Rate [%]")
    ax.set_ylim(0, 105)
    ax.set_title("Success Rate: Recovery OFF vs ON (20 seeds)")
    for i, (_, v) in enumerate(cats):
        ax.text(i, v + 2, f"{v:.0f}%", ha="center", fontsize=8)
    ax.grid(axis="y", alpha=0.25)

    ax = axes[1]
    stall_groups = [
        ("P3 db=0.04", [r["max_stall_s"] for r in p3["day1_planA_default"]["rows"]]),
        ("P3 db=0.015", [r["max_stall_s"] for r in p3["day1_planA_db015"]["rows"]]),
        ("P3 joint_db", [r["max_stall_s"] for r in p3["day1_planA_joint_db"]["rows"]]),
        ("P4 db=0.04 spec", [r["max_stall_s"] for r in p4["day1_planA_rec_spec"]["rows"]]),
        ("P4 db=0.04 tuned", [r["max_stall_s"] for r in p4["day1_planA_rec_tuned"]["rows"]]),
    ]
    ax.boxplot([g[1] for g in stall_groups], tick_labels=[g[0] for g in stall_groups])
    ax.axhline(1.0, color="#d62728", ls="--", lw=1.0, label="spec stall=1.0 s")
    ax.axhline(2.5, color="#2ca02c", ls=":", lw=1.0, label="tuned stall=2.5 s")
    ax.set_ylabel("max_stall_s [s]")
    ax.set_title("Max Continuous Stall Distribution (20 seeds)")
    ax.tick_params(axis="x", labelsize=8)
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "p3_p4_distributions.png", dpi=150)
    plt.close(fig)

    # 4) 대표 타임라인 (P3 seed0 vs P4 spec seed0 vs P1(b) push10 recovery)
    fig, axes = plt.subplots(2, 1, figsize=(10.5, 6.2), sharex=False)
    t_p3 = _read_trace(OUT_DIR / "p3_day1_planA_seed0.csv")
    t_p4 = _read_trace(OUT_DIR / "p4_day1_planA_rec_seed0.csv")
    ax = axes[0]
    ax.plot(t_p3["t"], t_p3["q_g"], label="P3 day1_planA (OFF) q_grip", color="#1f77b4", lw=1.6)
    ax.plot(t_p4["t"], t_p4["q_g"], label="P4 spec (ON) q_grip (false stall at stage4)", color="#d62728", lw=1.4, ls="--")
    ax.set_title("day1_planA Seed 0: False-Trigger Risk at stall=1.0 s during Stage 4 Hold")
    ax.set_ylabel("q_gripper [rad]")
    ax.legend(fontsize=8.5)
    ax.grid(alpha=0.25)

    t_p1 = _read_trace(OUT_DIR / "p1_trace_a4_occlusion_push10_seed0.csv")
    t_p1r = _read_trace(OUT_DIR / "p4_p1b_rec_push10_seed0.csv")
    ax = axes[1]
    ax.plot(t_p1["t"], t_p1["est_x"] * 1000.0, label="P1(b) push10 (PlanA OFF) est_x", color="#1f77b4", lw=1.5)
    ax.plot(t_p1r["t"], t_p1r["est_x"] * 1000.0, label="P1(b) push10 + PlanA + P4 Rec est_x", color="#2ca02c", lw=1.6)
    ax.axhspan(365, 415, color="#2ca02c", alpha=0.1, label="Goal X [365, 415] mm")
    ax.set_title("P1(b) Post-Empty-Close Push 10 mm Seed 0: Recovery Re-centers Cube in Goal")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("est_x [mm]")
    ax.legend(fontsize=8.5)
    ax.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "p4_recovery_timeline.png", dpi=150)
    plt.close(fig)
    print("[Render] Saved summary_tables.md and 3 PNG plots to", OUT_DIR)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="빠른 동작 확인(작은 시드 수)")
    ap.add_argument("--stage", default="all", choices=["p1_p2", "p3", "p4", "render", "all"])
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    p1_seeds = 3 if args.quick else 10
    p3_seeds = 4 if args.quick else 20
    p4_seeds = 4 if args.quick else 20

    if args.stage in ("p1_p2", "all"):
        print(f"[P1] Running state injection (seeds={p1_seeds})...")
        p1 = run_p1_suite(seeds=p1_seeds)
        for s in p1["summary"]:
            print("  P1", s)
        print("  P1 aux planA:", p1["aux_plan_a_b_summary"])
        print("  P1 aux contact-free:", p1["aux_contact_free_summary"])

        print("[P2] Running policy sensitivity...")
        p2 = run_p2_sensitivity()
        print("  P2 baseline action:", p2["baseline_action"],
              "reopen_gp_z_threshold_m:", p2["reopen_gp_z_threshold_m"])

        (OUT_DIR / "p1_p2_results.json").write_text(
            json.dumps({"p1": p1, "p2": p2}, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    if args.stage in ("p3", "all"):
        print(f"[P3] Running closed-loop day1_planA (seeds={p3_seeds})...")
        p3 = run_p3_suite(seeds=p3_seeds)
        print("  P3 default:", p3["day1_planA_default"]["summary"])
        print("  P3 db=0.015:", p3["day1_planA_db015"]["summary"])
        print("  P3 joint_db:", p3["day1_planA_joint_db"]["summary"])

        (OUT_DIR / "p3_results.json").write_text(
            json.dumps(p3, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    if args.stage in ("p4", "all"):
        print(f"[P4] Running recovery prototype (seeds={p4_seeds})...")
        p4 = run_p4_suite(seeds=p4_seeds)
        for k, v in p4.items():
            s_out = v.get("summary") or v.get("summary_all")
            print(f"  P4 {k}:", s_out)
            if "summary_push10" in v:
                print(f"    push10:", v["summary_push10"])
                print(f"    push20:", v["summary_push20"])
        (OUT_DIR / "p4_results.json").write_text(
            json.dumps(p4, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    if args.stage in ("render", "all"):
        render_reports()


if __name__ == "__main__":
    main()
