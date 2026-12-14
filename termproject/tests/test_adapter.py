"""RealRunnerAdapter(Plan A) 화이트박스 단위 시험.

실행: python -m tests.test_adapter
"""
from __future__ import annotations

import csv
import math
import sys
from pathlib import Path

import numpy as np
import yaml

from pickplace.controller import PolicyCore, ready_pose
from pickplace.env import DEFAULT_MODEL, rate_limited_delta, scene_path
from pickplace.kinematics import GRIPPER_INDEX, JOINT_NAMES, ROLL_INDEX, ArmKinematics
from real.policy_runner import CSV_HEADER, MinJerkTrajectory, RealRunnerAdapter, build_ready_trajectory, runner_ready_pose, select_runner_cfg
from real.recovery import RecoveryWrapper

ROOT = Path(__file__).resolve().parents[1]
RUN_CFG_PATH = ROOT / "runs" / "A_sym_v8" / "run_config.yaml"
REAL_CFG_PATH = ROOT / "real" / "config" / "real.yaml"
TRIAL1_CSV = ROOT / "logs" / "real" / "20261130_214814_trial1.csv"


class FakePolicy:
    """결정적 고정/함수형 가짜 정책."""

    def __init__(self, action=(0.0, 0.0, 0.0, 0.0, -1.0)) -> None:
        self._action = np.asarray(action, dtype=float)
        self._fn = None

    def set_action(self, action) -> None:
        self._fn = None
        self._action = np.asarray(action, dtype=float)

    def set_fn(self, fn) -> None:
        self._fn = fn

    def predict(self, obs, deterministic: bool = True):
        act = self._fn(obs) if self._fn is not None else self._action
        return np.asarray(act, dtype=float).copy(), None


BASELINE_SMOOTH_OFF = {"target_smooth_alpha": 1.0, "max_arm_target_delta_rad": 0.0}


def make_env_objects(rn_overrides: dict | None = None, action=(0.0, 0.0, 0.0, 0.0, -1.0)):
    cfg = yaml.safe_load(RUN_CFG_PATH.read_text(encoding="utf-8"))
    rcfg = yaml.safe_load(REAL_CFG_PATH.read_text(encoding="utf-8"))
    rn_cfg = dict(rcfg["runner"])
    if rn_overrides:
        rn_cfg.update(rn_overrides)
    c = cfg["control"]
    kin = ArmKinematics(
        DEFAULT_MODEL,
        iterations=c["ik_iterations"],
        damping=c["ik_damping"],
        orientation_weight=c["ik_orientation_weight"],
    )
    policy = FakePolicy(action=action)
    core = PolicyCore(cfg, kin, policy)
    q_ready = ready_pose(cfg, kin)
    adapter = RealRunnerAdapter(core, kin, q_ready, rn_cfg)
    return cfg, rn_cfg, kin, policy, core, q_ready, adapter


# ---------------------------------------------------------------------- Trim (T1~T6)
def test_T1_trim_accumulates_on_stationary_robot():
    _, rn, _, policy, core, q_ready, ad = make_env_objects()
    policy.set_action([0.0, 0.0, 1.0, 1.0, -1.0])
    dt = core.dt
    cxy = np.array([0.30, 0.0])

    # step 0: q_exp_prev is None -> q_trim stays 0
    q_cmd0, q_tgt0, _, _, meta0 = ad.step(0.0, q_ready, cxy, 0.0)
    assert np.allclose(meta0["q_trim"], 0.0), f"step 0 trim must be 0, got {meta0['q_trim']}"
    assert np.allclose(q_cmd0, q_tgt0)

    expected_shortfall = np.clip(q_tgt0[:5] - q_ready[:5], -ad.step_lim_arm, ad.step_lim_arm)
    # step 1: shortfall = expected_shortfall
    q_cmd1, q_tgt1, _, _, meta1 = ad.step(dt, q_ready, cxy, 0.0)
    expected_trim1 = np.where(
        np.abs(expected_shortfall) > ad.trim_dz,
        np.clip(ad.trim_ki * expected_shortfall * dt, -ad.trim_max, ad.trim_max),
        0.0,
    )
    assert np.allclose(meta1["q_trim"][:5], expected_trim1, atol=1e-12), (
        f"mismatch: {meta1['q_trim'][:5]} vs {expected_trim1}"
    )
    assert np.allclose(q_cmd1[:5], q_tgt1[:5] + expected_trim1, atol=1e-12)
    for idx in range(5):
        if abs(expected_shortfall[idx]) > ad.trim_dz:
            assert np.sign(meta1["q_trim"][idx]) == np.sign(expected_shortfall[idx])


def test_T2_trim_saturates_at_trim_max_rad():
    _, _, _, policy, core, q_ready, ad = make_env_objects()
    dt = core.dt
    cxy = np.array([0.30, 0.0])
    # Positive saturation via positive yaw command
    policy.set_action([0.0, 0.0, 0.0, 1.0, -1.0])
    for i in range(60):
        _, _, _, _, meta = ad.step(i * dt, q_ready, cxy, 0.0)
    cap = ad.trim_max
    cfg_cap = float(yaml.safe_load(REAL_CFG_PATH.read_text(encoding="utf-8"))["runner"]["trim_max_rad"])
    assert math.isclose(cap, cfg_cap, abs_tol=1e-12)
    assert math.isclose(meta["q_trim"][4], cap, rel_tol=0, abs_tol=1e-12), (
        f"expected +{cap} saturation, got {meta['q_trim'][4]}"
    )

    # Negative saturation via negative yaw command
    ad.reset()
    policy.set_action([0.0, 0.0, 0.0, -1.0, -1.0])
    for i in range(60):
        _, _, _, _, meta = ad.step(i * dt, q_ready, cxy, 0.0)
    assert math.isclose(meta["q_trim"][4], -cap, rel_tol=0, abs_tol=1e-12), (
        f"expected -{cap} saturation, got {meta['q_trim'][4]}"
    )


def test_T3_trim_deadzone():
    cfg, _, _, policy, core, q_ready, ad = make_env_objects(rn_overrides=BASELINE_SMOOTH_OFF)
    dt = core.dt
    cxy = np.array([0.30, 0.0])
    yaw_scale = float(cfg["control"]["action_scale"][3])

    # Exactly at deadzone 0.002 rad on wrist_roll (idx 4): must NOT accumulate
    policy.set_action([0.0, 0.0, 0.0, 0.002 / yaw_scale, -1.0])
    for i in range(20):
        _, _, _, _, meta = ad.step(i * dt, q_ready, cxy, 0.0)
    assert abs(meta["q_trim"][4]) == 0.0, f"at deadzone 0.002 should not accumulate, got {meta['q_trim'][4]}"

    # Slightly below deadzone (0.0015 rad): must NOT accumulate
    ad.reset()
    policy.set_action([0.0, 0.0, 0.0, 0.0015 / yaw_scale, -1.0])
    for i in range(20):
        _, _, _, _, meta = ad.step(i * dt, q_ready, cxy, 0.0)
    assert abs(meta["q_trim"][4]) == 0.0, f"below deadzone should not accumulate, got {meta['q_trim'][4]}"

    # Slightly above deadzone (0.0025 rad): MUST accumulate
    ad.reset()
    policy.set_action([0.0, 0.0, 0.0, 0.0025 / yaw_scale, -1.0])
    ad.step(0.0, q_ready, cxy, 0.0)
    _, _, _, _, meta = ad.step(dt, q_ready, cxy, 0.0)
    expected = ad.trim_ki * 0.0025 * dt
    assert math.isclose(meta["q_trim"][4], expected, abs_tol=1e-12), (
        f"above deadzone expected {expected}, got {meta['q_trim'][4]}"
    )


def test_T4_trim_2x_rewind_when_opposite_sign():
    cfg, _, _, policy, core, q_ready, ad = make_env_objects(rn_overrides=BASELINE_SMOOTH_OFF)
    dt = core.dt
    cxy = np.array([0.30, 0.0])
    yaw_scale = float(cfg["control"]["action_scale"][3])

    # Build positive trim on wrist_roll (idx 4)
    delta = 0.02  # within step_lim_arm[4] = 0.0275
    policy.set_action([0.0, 0.0, 0.0, delta / yaw_scale, -1.0])
    ad.step(0.0, q_ready, cxy, 0.0)
    _, _, _, _, meta1 = ad.step(dt, q_ready, cxy, 0.0)
    trim_pos = meta1["q_trim"][4]
    assert math.isclose(trim_pos, ad.trim_ki * delta * dt, abs_tol=1e-12)

    # Now reverse command so shortfall < 0 while q_trim > 0
    policy.set_action([0.0, 0.0, 0.0, -delta / yaw_scale, -1.0])
    ad.step(2 * dt, q_ready, cxy, 0.0)
    # Note: step at 2*dt still sees q_exp_prev from step 1 (+delta)!
    # So step at 3*dt sees q_exp_prev from step 2 (-delta)
    _, _, _, _, meta2 = ad.step(2 * dt, q_ready, cxy, 0.0) if False else (None, None, None, None, None)
    trim_after_step2 = ad.q_trim[4]
    assert math.isclose(trim_after_step2, 2 * ad.trim_ki * delta * dt, abs_tol=1e-12)

    # Step 3 now has shortfall = -delta while q_trim[4] = trim_after_step2 > 0 -> 2x rate!
    _, _, _, _, meta3 = ad.step(3 * dt, q_ready, cxy, 0.0)
    expected_after_rewind = trim_after_step2 + 2.0 * ad.trim_ki * (-delta) * dt
    assert math.isclose(meta3["q_trim"][4], expected_after_rewind, abs_tol=1e-12), (
        f"expected 2x rewind to {expected_after_rewind}, got {meta3['q_trim'][4]}"
    )


def test_T5_day1_stall_steps_to_exceed_0p04rad():
    _, _, _, policy, core, q_ready, ad = make_env_objects()
    dt = core.dt
    q_stall = np.array([0.0, 0.9664, -1.017, 1.6368, 0.0107, -0.0838], dtype=float)
    # Day 1 stall: policy outputs dz=+1, grip=+0.5 (closed hold)
    policy.set_action([0.0, 0.0, 1.0, 0.0, 0.5])
    cxy = None  # cube occluded on day 1

    steps_to_exceed = None
    per_joint_exceed = {}
    diff_at_exceed = None
    q_trim_at_exceed = None
    # Note: step 0 initializes q_exp_prev; step 1 is first trim update.
    for step_idx in range(1, 50):
        t = (step_idx - 1) * dt
        q_cmd, q_tgt, _, _, meta = ad.step(t, q_stall, cxy, None)
        diff = np.abs(q_cmd[:5] - q_stall[:5])
        for j in range(5):
            if j not in per_joint_exceed and diff[j] > 0.04:
                per_joint_exceed[j] = (step_idx, float(diff[j]))
        if steps_to_exceed is None and float(np.max(diff)) > 0.04:
            steps_to_exceed = step_idx
            diff_at_exceed = diff.copy()
            q_trim_at_exceed = meta["q_trim"].copy()
            break

    # Also measure excluding step 0 (trim update count = steps_to_exceed - 1)
    assert steps_to_exceed is not None, "never exceeded 0.04 rad"
    assert steps_to_exceed <= 15, f"took unexpectedly long: {steps_to_exceed}"
    print(
        f"  [T5] steps_to_exceed_0p04rad(total_steps)={steps_to_exceed}, "
        f"trim_updates={steps_to_exceed - 1}, "
        f"max_diff={float(np.max(diff_at_exceed)):.5f} rad, "
        f"diffs={np.round(diff_at_exceed, 5).tolist()}, "
        f"q_trim={np.round(q_trim_at_exceed[:5], 5).tolist()}, "
        f"per_joint_first={per_joint_exceed}"
    )
    return steps_to_exceed


def test_T6_trim_never_applied_to_gripper():
    _, _, _, policy, core, q_ready, ad = make_env_objects()
    dt = core.dt
    cxy = np.array([0.30, 0.0])
    # Huge gripper shortfall: q_meas[5]=0.55 while policy commands close (g_closed=-0.1)
    policy.set_action([0.0, 0.0, 1.0, 1.0, 1.0])
    for i in range(30):
        q_cmd, q_tgt, _, _, meta = ad.step(i * dt, q_ready, cxy, 0.0)
        assert meta["q_trim"][GRIPPER_INDEX] == 0.0
        assert q_cmd[GRIPPER_INDEX] == q_tgt[GRIPPER_INDEX]


# ---------------------------------------------------------------------- Freeze (F1~F6)
def test_F1_freeze_triggers_within_dist_and_height():
    _, _, kin, policy, core, q_ready, ad = make_env_objects()
    dt = core.dt
    policy.set_action([0.0, 0.0, 0.0, 0.0, -1.0])

    # Place q_meas so grasp_point is at z < 0.055 (e.g. [0.30, 0.0, 0.04])
    q_low, err = kin.solve(q_ready, [0.30, 0.0, 0.04])
    assert err < 1e-3
    true_xy = np.array([0.30, 0.0])
    # Step 0 initializes estimator.xy = true_xy (not frozen since _saw_fresh_det is False & estimator.xy is None)
    assert ad._saw_fresh_det is False
    _, _, _, _, meta0 = ad.step(0.0, q_ready, true_xy, 0.0)
    assert not meta0["vision_frozen"]
    assert ad._saw_fresh_det is True
    assert np.allclose(core.estimator.xy, true_xy)

    # Now arm is near cube (dist < 0.045, z = 0.04 < 0.055) and camera reports biased xy
    biased_xy = np.array([0.312, 0.005])
    _, _, _, _, meta1 = ad.step(dt, q_low, biased_xy, 0.3)
    assert meta1["vision_frozen"] is True
    assert core.estimator.visible is False, "cxy_eff=None should make estimator.visible False"
    assert np.allclose(core.estimator.xy, true_xy), "estimator.xy must stay frozen at true_xy"


def test_F2_freeze_requires_both_dist_and_height():
    _, rn, kin, policy, core, q_ready, ad = make_env_objects(rn_overrides={"freeze_vision_max_z_m": 0.065})
    dt = core.dt
    policy.set_action([0.0, 0.0, 0.0, 0.0, -1.0])
    cube_xy = np.array([0.30, 0.0])

    # Case A: dist < 0.06 (0.0 m) AND z >= 0.065 (0.070 m) -> NOT frozen
    q_high_near, err = kin.solve(q_ready, [0.30, 0.0, 0.070])
    assert err < 1e-3
    assert kin.fk(q_high_near)["grasp_point"][2] >= 0.065
    ad.step(0.0, q_ready, cube_xy, 0.0)
    new_xy = np.array([0.302, 0.001])
    _, _, _, _, meta_a = ad.step(dt, q_high_near, new_xy, 0.0)
    assert meta_a["vision_frozen"] is False
    assert np.allclose(core.estimator.xy, new_xy)

    # Case B: dist >= 0.06 (0.07 m away) AND z < 0.065 (0.04 m) -> NOT frozen
    q_low_far, err = kin.solve(q_ready, [0.23, 0.0, 0.04])
    assert err < 1e-3
    gp_b = kin.fk(q_low_far)["grasp_point"]
    assert gp_b[2] < 0.065 and np.linalg.norm(gp_b[:2] - new_xy) >= 0.06
    new_xy2 = np.array([0.304, -0.001])
    _, _, _, _, meta_b = ad.step(2 * dt, q_low_far, new_xy2, 0.0)
    assert meta_b["vision_frozen"] is False
    assert np.allclose(core.estimator.xy, new_xy2)


def test_F3_freeze_disabled_when_grip_closed_cmd():
    _, _, kin, policy, core, q_ready, ad = make_env_objects()
    dt = core.dt
    cube_xy = np.array([0.30, 0.0])
    q_low, _ = kin.solve(q_ready, [0.30, 0.0, 0.04])

    # Step 0 sets estimator.xy and issues action[4]=+1 so core.grip_closed_cmd becomes True
    policy.set_action([0.0, 0.0, 0.0, 0.0, 1.0])
    ad.step(0.0, q_ready, cube_xy, 0.0)
    assert core.grip_closed_cmd is True

    # Step 1: within dist and height, but grip_closed_cmd is True -> must NOT freeze
    new_xy = np.array([0.305, 0.0])
    _, _, _, _, meta1 = ad.step(dt, q_low, new_xy, 0.0)
    assert meta1["vision_frozen"] is False


def test_F4_freeze_not_active_when_estimator_xy_is_none():
    _, _, kin, policy, core, q_ready, ad = make_env_objects()
    policy.set_action([0.0, 0.0, 0.0, 0.0, -1.0])
    q_low, _ = kin.solve(q_ready, [0.30, 0.0, 0.04])
    assert core.estimator.xy is None
    assert ad._saw_fresh_det is False
    _, _, _, _, meta0 = ad.step(0.0, q_low, np.array([0.30, 0.0]), 0.0)
    assert meta0["vision_frozen"] is False
    assert ad._saw_fresh_det is True
    assert core.estimator.xy is not None


def test_F5_freeze_unfreezes_when_lifting_above_max_z():
    _, _, kin, policy, core, q_ready, ad = make_env_objects()
    dt = core.dt
    policy.set_action([0.0, 0.0, 0.0, 0.0, -1.0])
    cube_xy = np.array([0.30, 0.0])
    q_low, _ = kin.solve(q_ready, [0.30, 0.0, 0.04])
    q_high, _ = kin.solve(q_ready, [0.30, 0.0, 0.075])

    ad.step(0.0, q_ready, cube_xy, 0.0)
    _, _, _, _, meta_frozen = ad.step(dt, q_low, np.array([0.315, 0.0]), 0.0)
    assert meta_frozen["vision_frozen"] is True
    assert np.allclose(core.estimator.xy, cube_xy)

    # Lift back above 0.065 m -> unfreezes and accepts new measurement
    updated_xy = np.array([0.301, 0.002])
    _, _, _, _, meta_unfrozen = ad.step(2 * dt, q_high, updated_xy, 0.0)
    assert meta_unfrozen["vision_frozen"] is False
    assert np.allclose(core.estimator.xy, updated_xy)
    assert core.estimator.visible is True


def test_F6_day1_trial1_freeze_timing():
    _, _, kin, policy, core, q_ready, ad = make_env_objects()
    policy.set_action([0.0, 0.0, 0.0, 0.0, -1.0])

    first_freeze_t = None
    first_frozen_xy = None
    first_gp = None
    first_dist = None
    frozen_ranges = []
    with TRIAL1_CSV.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            t = float(row["t"])
            if t > 6.0:
                break
            q_meas = np.array([float(row[f"q_{n}"]) for n in JOINT_NAMES], dtype=float)
            vis = int(row["cube_visible"]) == 1
            cxy = np.array([float(row["cube_x"]), float(row["cube_y"])], dtype=float) if vis else None
            cyaw = float(row["cube_yaw"]) if vis else None
            _, _, _, info, meta = ad.step(t, q_meas, cxy, cyaw)
            if meta["vision_frozen"]:
                frozen_ranges.append(t)
                if first_freeze_t is None:
                    first_freeze_t = t
                    first_frozen_xy = core.estimator.xy.copy()
                    first_gp = kin.fk(q_meas)["grasp_point"].copy()
                    first_dist = float(np.linalg.norm(first_gp[:2] - first_frozen_xy))

    assert first_freeze_t is not None, "freeze never turned on during 0..6 s"
    assert first_freeze_t < 2.84, f"freeze turned on at {first_freeze_t}s >= bias start 2.84s"
    print(
        f"  [F6] freeze_first_on_t_s={first_freeze_t:.3f}, "
        f"freeze_frozen_xy={[round(float(v), 5) for v in first_frozen_xy]}, "
        f"gp_at_freeze={[round(float(v), 5) for v in first_gp]}, "
        f"horiz_dist_m={first_dist:.5f}, frozen_steps={len(frozen_ranges)}, "
        f"last_frozen_t={frozen_ranges[-1]:.3f} (< 2.84s bias onset: {first_freeze_t < 2.84})"
    )
    return first_freeze_t, first_frozen_xy


# ---------------------------------------------------------------------- Close Hold (C1~C6)
def test_C1_close_hold_captures_and_holds_arm_target():
    _, _, _, policy, core, q_ready, ad = make_env_objects()
    dt = core.dt
    cxy = np.array([0.30, 0.0])

    # Open step first
    policy.set_action([0.0, 0.0, 0.0, 0.0, -1.0])
    ad.step(0.0, q_ready, cxy, 0.0)

    # Transition to action[4] > 0 while policy commands x/z/yaw motion
    policy.set_action([1.0, -0.5, -1.0, 1.0, 1.0])
    _, q_tgt1, _, _, meta1 = ad.step(dt, q_ready, cxy, 0.0)
    assert meta1["hold_close"] is True
    held_arm = q_tgt1[:5].copy()
    assert ad.close_hold_arm_q is not None and np.allclose(ad.close_hold_arm_q, held_arm)

    # Subsequent steps with completely different arm actions must still output held_arm
    q_closing = q_ready.copy()
    q_closing[GRIPPER_INDEX] = 0.45  # > 0.20, moving > 0.008 rad each step
    policy.set_action([-1.0, 1.0, 1.0, -1.0, 0.5])
    _, q_tgt2, _, _, meta2 = ad.step(2 * dt, q_closing, cxy, 0.0)
    assert meta2["hold_close"] is True
    assert np.allclose(q_tgt2[:5], held_arm), "arm target must stay locked to close_hold_arm_q"


def test_C2_close_hold_releases_at_gripper_threshold():
    _, _, _, policy, core, q_ready, ad = make_env_objects()
    dt = core.dt
    cxy = np.array([0.30, 0.0])
    policy.set_action([1.0, 0.0, 0.0, 0.0, 1.0])
    assert math.isclose(ad.close_hold_q, 0.16, abs_tol=1e-12)

    # g=0.35 -> still holding
    q = q_ready.copy()
    q[GRIPPER_INDEX] = 0.35
    _, _, _, _, meta1 = ad.step(0.0, q, cxy, 0.0)
    assert meta1["hold_close"] is True

    # g=0.161 (> close_hold_q_rad 0.16) -> still holding
    q[GRIPPER_INDEX] = 0.161
    _, _, _, _, meta2 = ad.step(dt, q, cxy, 0.0)
    assert meta2["hold_close"] is True

    # g=0.16 (<= close_hold_q_rad 0.16) -> released! Use a different action so new target differs from held pose
    policy.set_action([-1.0, 0.0, 1.0, 1.0, 1.0])
    q[GRIPPER_INDEX] = 0.16
    _, q_tgt3, _, _, meta3 = ad.step(2 * dt, q, cxy, 0.0)
    assert meta3["hold_close"] is False
    assert ad.close_hold_done is True
    assert not np.allclose(q_tgt3[:5], ad.close_hold_arm_q)


def test_C3_close_hold_releases_at_max_time():
    _, _, _, policy, core, q_ready, ad = make_env_objects()
    dt = core.dt
    cxy = np.array([0.30, 0.0])
    policy.set_action([1.0, 0.0, 0.0, 0.0, 1.0])

    # Keep gripper moving back and forth (> 0.008 rad) above 0.20 so stall never triggers
    t = 0.0
    for i in range(26):  # 26 * 0.05 = 1.30 s at i=26, so i=0..25 -> t=0..1.25 s
        q = q_ready.copy()
        q[GRIPPER_INDEX] = 0.45 if (i % 2 == 0) else 0.42
        _, _, _, _, meta = ad.step(t, q, cxy, 0.0)
        assert meta["hold_close"] is True, f"should still hold at t={t:.2f}"
        t += dt

    # At t = 1.30 s (elapsed >= 1.3), must release
    q = q_ready.copy()
    q[GRIPPER_INDEX] = 0.45
    _, _, _, _, meta_end = ad.step(1.30, q, cxy, 0.0)
    assert meta_end["hold_close"] is False
    assert ad.close_hold_done is True


def test_C4_close_hold_releases_on_stall_after_0p30s():
    _, _, _, policy, core, q_ready, ad = make_env_objects()
    dt = core.dt
    cxy = np.array([0.30, 0.0])
    policy.set_action([1.0, 0.0, 0.0, 0.0, 1.0])

    # Gripper stalls at 0.32 rad (e.g. gripping a cube), changes < 0.008 rad
    q = q_ready.copy()
    q[GRIPPER_INDEX] = 0.32
    # t=0.00: first tick initializes close_stall_acc == 0.0 (no dt pre-accumulation)
    # t=0.05..0.25: elapsed < 0.30 -> must still hold!
    for i in range(6):
        t = i * dt
        _, _, _, _, meta = ad.step(t, q, cxy, 0.0)
        if i == 0:
            assert ad.close_stall_acc == 0.0, f"first tick stall_acc must be 0.0, got {ad.close_stall_acc}"
        assert meta["hold_close"] is True, f"must not release before 0.30s (t={t:.2f})"
    assert math.isclose(ad.close_stall_acc, 0.25, abs_tol=1e-9)

    # At t=0.30: elapsed >= 0.30 and stall_acc >= 0.25 -> releases!
    _, _, _, _, meta_rel = ad.step(0.30, q, cxy, 0.0)
    assert meta_rel["hold_close"] is False
    assert ad.close_hold_done is True


def test_C5_close_hold_resets_on_open_and_retriggers():
    _, _, _, policy, core, q_ready, ad = make_env_objects()
    dt = core.dt
    cxy = np.array([0.30, 0.0])

    # Trigger and complete close_hold (g <= close_hold_q_rad 0.16)
    policy.set_action([1.0, 0.0, 0.0, 0.0, 1.0])
    q_low_g = q_ready.copy()
    q_low_g[GRIPPER_INDEX] = 0.15
    ad.step(0.0, q_low_g, cxy, 0.0)
    assert ad.close_hold_done is True

    # Open command (action[4] <= 0) -> full reset of close_hold state
    policy.set_action([0.0, 0.0, 0.0, 0.0, 0.0])
    _, _, _, _, meta_open = ad.step(dt, q_ready, cxy, 0.0)
    assert meta_open["hold_close"] is False
    assert ad.close_hold_t0 is None
    assert ad.close_hold_arm_q is None
    assert ad.close_last_g is None
    assert ad.close_stall_acc == 0.0
    assert ad.close_hold_done is False

    # Close again from a shifted pose -> starts fresh with new close_hold_arm_q == q_shifted[:5] & t0
    q_shifted = q_ready.copy()
    q_shifted[0] += 0.15
    policy.set_action([0.0, 1.0, 0.0, 0.0, 0.5])
    _, q_tgt_new, _, _, meta_re = ad.step(5.0, q_shifted, cxy, 0.0)
    assert meta_re["hold_close"] is True
    assert ad.close_hold_t0 == 5.0
    assert np.allclose(ad.close_hold_arm_q, q_shifted[:5])
    assert np.allclose(ad.close_hold_arm_q, q_tgt_new[:5])


def test_C6_close_hold_disabled_when_null():
    _, _, _, policy, core, q_ready, ad = make_env_objects(rn_overrides={"close_hold_q_rad": None})
    cxy = np.array([0.30, 0.0])
    policy.set_action([1.0, 0.0, 0.0, 0.0, 1.0])
    _, q_tgt, _, _, meta = ad.step(0.0, q_ready, cxy, 0.0)
    assert meta["hold_close"] is False
    assert ad.close_hold_t0 is None
    assert ad.close_hold_arm_q is None
    # Verify arm target actually moved from q_ready (not held)
    assert np.linalg.norm(q_tgt[:5] - q_ready[:5]) > 1e-4


# ---------------------------------------------------------------------- Gripper Offset (G1~G3)
def test_G1_raw_policy_roundtrip():
    _, _, _, _, _, q_ready, ad = make_env_objects()
    for g_pol in [-0.10, 0.0, 0.20, 0.55]:
        q_pol = q_ready.copy()
        q_pol[GRIPPER_INDEX] = g_pol
        q_raw = ad.policy_to_raw_q(q_pol)
        assert np.allclose(q_raw[:5], q_pol[:5], atol=1e-12)
        boost = ad.grip_open_boost if g_pol > 0.3 else 0.0
        assert math.isclose(q_raw[GRIPPER_INDEX] - q_pol[GRIPPER_INDEX], ad.grip_off + boost, abs_tol=1e-12)
        q_back = ad.raw_to_policy_q(q_raw)
        if g_pol > 0.3:
            # boost is one-way (open only): back-conversion leaves exactly the boost
            assert math.isclose(q_back[GRIPPER_INDEX] - q_pol[GRIPPER_INDEX], boost, abs_tol=1e-12)
            assert np.allclose(q_back[:5], q_pol[:5], atol=1e-12)
        else:
            assert np.allclose(q_back, q_pol, atol=1e-12)


def test_G2_policy_to_raw_jump_clip_and_step_limit_override():
    _, _, _, _, _, q_ready, ad = make_env_objects()
    q_meas = q_ready.copy()
    q_pol = q_ready.copy()
    q_pol[0] += 1.0  # exceeds max_target_jump_rad (0.35)
    q_pol[GRIPPER_INDEX] = -0.10  # jump from 0.55 is -0.65 -> clipped to 0.55 - 0.35 = 0.20

    # Default max_jump = 0.35
    q_raw_def = ad.policy_to_raw_q(q_pol, q_meas_pol=q_meas)
    assert math.isclose(q_raw_def[0], q_meas[0] + 0.35, abs_tol=1e-12)
    # clipped gripper target (0.20) is <= 0.3 -> offset only, no open boost
    assert q_meas[GRIPPER_INDEX] - 0.35 <= 0.3
    assert math.isclose(q_raw_def[GRIPPER_INDEX], (q_meas[GRIPPER_INDEX] - 0.35) + ad.grip_off, abs_tol=1e-12)

    # Explicit step_limit = 0.15 overrides max_jump
    q_raw_step = ad.policy_to_raw_q(q_pol, q_meas_pol=q_meas, step_limit=0.15)
    assert math.isclose(q_raw_step[0], q_meas[0] + 0.15, abs_tol=1e-12)
    # 0.55 - 0.15 = 0.40 > 0.3 -> open boost applies on top of offset
    g_clip = q_meas[GRIPPER_INDEX] - 0.15
    boost = ad.grip_open_boost if g_clip > 0.3 else 0.0
    assert math.isclose(q_raw_step[GRIPPER_INDEX], g_clip + ad.grip_off + boost, abs_tol=1e-12)


def test_G3_gripper_open_boost_threshold_and_ghi_clip():
    _, _, kin, _, _, q_ready, ad = make_env_objects(rn_overrides={"gripper_open_boost_rad": 0.10})
    lim_hi = float(kin.ranges[GRIPPER_INDEX, 1])
    g_hi = lim_hi + abs(ad.grip_off) + max(0.0, ad.grip_open_boost)

    # q_pol[5] = 0.30 (not > 0.3) -> NO boost
    q_at = q_ready.copy()
    q_at[GRIPPER_INDEX] = 0.30
    q_raw_at = ad.policy_to_raw_q(q_at)
    assert math.isclose(q_raw_at[GRIPPER_INDEX], 0.30 + 0.07, abs_tol=1e-12)

    # q_pol[5] = 0.31 (> 0.3) -> boost applied (+0.10)
    q_above = q_ready.copy()
    q_above[GRIPPER_INDEX] = 0.31
    q_raw_above = ad.policy_to_raw_q(q_above)
    assert math.isclose(q_raw_above[GRIPPER_INDEX], 0.31 + 0.07 + 0.10, abs_tol=1e-12)

    # q_pol[5] = lim_hi + 0.5 -> clipped to lim_hi before offset+boost, then clipped to g_hi
    q_over = q_ready.copy()
    q_over[GRIPPER_INDEX] = lim_hi + 0.5
    q_raw_over = ad.policy_to_raw_q(q_over)
    g_hi = min(g_hi, float(ad.raw_limits[GRIPPER_INDEX, 1]))
    assert math.isclose(q_raw_over[GRIPPER_INDEX], g_hi, abs_tol=1e-12)


# ---------------------------------------------------------------------- Interaction (I1~I2)
def test_I1_close_hold_does_not_misaccumulate_trim_when_tracking():
    _, _, _, policy, core, q_ready, ad = make_env_objects()
    dt = core.dt
    cxy = np.array([0.30, 0.0])

    # Start closing with non-zero arm action; robot follows q_exp_prev (velocity-limited tracking)
    # until it reaches close_hold_arm_q, while core keeps requesting [1, 1, -1, 1, 1].
    policy.set_action([1.0, 1.0, -1.0, 1.0, 1.0])
    q_curr = q_ready.copy()
    _, q_tgt0, _, _, meta0 = ad.step(0.0, q_curr, cxy, 0.0)
    assert meta0["hold_close"] is True
    held = q_tgt0[:5].copy()

    # Track q_exp_prev exactly (within step_lim_arm), so robot reaches held in ~6 steps
    for i in range(1, 12):
        q_curr[:5] = ad.q_exp_prev.copy()
        q_curr[GRIPPER_INDEX] = 0.55 - 0.025 * i  # keeps moving > 0.008 so no stall, stays > 0.20
        _, q_tgt, _, _, meta = ad.step(i * dt, q_curr, cxy, 0.0)
        assert meta["hold_close"] is True
        assert np.allclose(q_tgt[:5], held)
        assert np.allclose(meta["q_trim"], 0.0, atol=1e-12), (
            f"trim mis-accumulated at step {i} during close_hold: {meta['q_trim']}"
        )
    # By step 11 robot has reached held pose and q_exp_prev == held
    assert np.allclose(q_curr[:5], held, atol=1e-12)
    assert np.allclose(ad.q_exp_prev, held, atol=1e-12)

    # Stationary robot during close_hold must capture q_meas[:5] (gap == 0) and freeze q_trim at 0
    ad.reset()
    policy.set_action([1.0, 0.0, -1.0, 1.0, 1.0])
    _, q_tgt_cap, _, _, meta_cap = ad.step(0.0, q_ready, cxy, 0.0)
    assert meta_cap["hold_close"] is True
    gap = np.abs(q_tgt_cap[:5] - q_ready[:5])
    assert float(np.max(gap)) == 0.0, f"close_hold must capture q_meas[:5], got gap={gap}"
    for i in range(1, 5):
        q_s = q_ready.copy()
        q_s[GRIPPER_INDEX] = 0.55 - 0.025 * i
        _, _, _, _, meta_s = ad.step(i * dt, q_s, cxy, 0.0)
        assert meta_s["hold_close"] is True
        assert np.allclose(meta_s["q_trim"], 0.0, atol=1e-12)
    print(
        f"  [I1] tracking_trim_max=0.0, "
        f"stationary_capture_gap_max={float(np.max(gap)):.5f}, "
        f"stationary_trim_after_4steps={np.round(ad.q_trim[:5], 5).tolist()}"
    )


def test_I2_reset_clears_all_state():
    _, _, _, policy, core, q_ready, ad = make_env_objects()
    dt = core.dt
    cxy = np.array([0.30, 0.0])

    # Step 0..1: open gripper with non-zero upward/yaw command so q_trim accumulates
    policy.set_action([1.0, 0.0, 1.0, 1.0, -1.0])
    ad.step(0.0, q_ready, cxy, 0.0)
    ad.step(dt, q_ready, cxy, 0.0)
    assert np.any(ad.q_trim != 0.0)
    assert ad._saw_fresh_det is True
    assert ad._q_prev_meas is not None

    # Step 2: close command activates close_hold and core.grip_closed_cmd
    policy.set_action([1.0, 0.0, -1.0, 1.0, 1.0])
    ad.step(2 * dt, q_ready, cxy, 0.0)
    assert ad.q_exp_prev is not None
    assert ad.close_hold_t0 is not None
    assert ad.close_hold_arm_q is not None
    assert core.steps == 3
    assert core.grip_closed_cmd is True
    assert core.estimator.xy is not None

    ad.reset()
    assert np.all(ad.q_trim == 0.0)
    assert ad.q_exp_prev is None
    assert ad._q_prev_meas is None
    assert ad._last_a_dz == 0.0
    assert ad._saw_fresh_det is False
    assert ad.close_hold_t0 is None
    assert ad.close_hold_arm_q is None
    assert ad.close_last_g is None
    assert ad.close_stall_acc == 0.0
    assert ad.close_hold_done is False
    assert core.steps == 0
    assert core.grip_closed_cmd is False
    assert core.estimator.xy is None
    assert core.estimator.visible is False


# ---------------------------------------------------------------------- P0 / P1 Regressions
def test_P0_close_hold_captures_q_meas_and_freezes_trim():
    _, _, _, policy, core, q_ready, ad = make_env_objects(rn_overrides={"close_hold_open_thresh": -0.2})
    dt = core.dt
    cxy = np.array([0.30, 0.0])

    # Build pre-existing non-zero q_trim while gripper is open
    policy.set_action([0.0, 0.0, 1.0, 1.0, -1.0])
    ad.step(0.0, q_ready, cxy, 0.0)
    _, _, _, _, meta_pre = ad.step(dt, q_ready, cxy, 0.0)
    trim_before_hold = meta_pre["q_trim"].copy()
    assert np.any(trim_before_hold != 0.0)

    # Enter close_hold on stationary robot: must capture q_ready[:5] and freeze q_trim
    policy.set_action([1.0, -1.0, -1.0, 1.0, 0.8])
    for i in range(2, 7):
        q_s = q_ready.copy()
        q_s[GRIPPER_INDEX] = 0.55 - 0.02 * (i - 2)
        _, q_tgt, _, _, meta = ad.step(i * dt, q_s, cxy, 0.0)
        assert meta["hold_close"] is True
        assert np.allclose(q_tgt[:5], q_ready[:5], atol=1e-12)
        assert np.allclose(meta["q_trim"], trim_before_hold, atol=1e-12)

    # Hysteresis: action[4] = -0.1 (> -0.2) stays in hold; action[4] = -0.2 (<= -0.2) releases
    policy.set_action([1.0, 0.0, 0.0, 0.0, -0.1])
    _, _, _, _, meta_hyst = ad.step(7 * dt, q_ready, cxy, 0.0)
    assert meta_hyst["hold_close"] is True
    assert np.allclose(meta_hyst["q_trim"], trim_before_hold, atol=1e-12)

    policy.set_action([1.0, 0.0, 0.0, 0.0, -0.2])
    _, _, _, _, meta_rel = ad.step(8 * dt, q_ready, cxy, 0.0)
    assert meta_rel["hold_close"] is False


def test_P0_freeze_blocked_until_fresh_det_after_reset():
    _, _, kin, policy, core, q_ready, ad = make_env_objects()
    dt = core.dt
    policy.set_action([0.0, 0.0, 0.0, 0.0, -1.0])
    q_low, err = kin.solve(q_ready, [0.30, 0.0, 0.04])
    assert err < 1e-3

    # Warm up and freeze once, then reset
    ad.step(0.0, q_ready, np.array([0.30, 0.0]), 0.0)
    _, _, _, _, meta_pre = ad.step(dt, q_low, np.array([0.31, 0.0]), 0.0)
    assert meta_pre["vision_frozen"] is True

    ad.reset()
    assert ad._saw_fresh_det is False

    # Even if estimator.xy were populated before any fresh detection, cxy=None must NOT freeze
    core.estimator.xy = np.array([0.30, 0.0])
    _, _, _, _, meta_none = ad.step(0.0, q_low, None, None)
    assert meta_none["vision_frozen"] is False
    assert ad._saw_fresh_det is False

    # First fresh detection after reset must NOT be frozen (updates estimator instead)
    fresh_xy = np.array([0.305, 0.002])
    _, _, _, _, meta_first = ad.step(dt, q_low, fresh_xy, 0.0)
    assert meta_first["vision_frozen"] is False
    assert ad._saw_fresh_det is True
    assert np.allclose(core.estimator.xy, fresh_xy)

    # Second fresh detection while still inside freeze zone CAN freeze
    _, _, _, _, meta_second = ad.step(2 * dt, q_low, np.array([0.320, 0.010]), 0.0)
    assert meta_second["vision_frozen"] is True
    assert np.allclose(core.estimator.xy, fresh_xy)


def test_P1_floor_anti_windup_stops_downward_trim():
    _, _, kin, policy, core, q_ready, ad = make_env_objects()
    dt = core.dt
    cxy = np.array([0.30, 0.0])
    q_floor, err = kin.solve(q_ready, [0.30, 0.0, 0.010])
    assert err < 1e-3
    assert kin.fk(q_floor)["grasp_point"][2] <= 0.012

    # Stationary at gp_z <= 0.012 while policy commands downward (a_dz = -1.0): trim must stay 0
    policy.set_action([0.0, 0.0, -1.0, 0.0, -1.0])
    for i in range(10):
        _, _, _, _, meta = ad.step(i * dt, q_floor, cxy, 0.0)
        assert np.allclose(meta["q_trim"], 0.0, atol=1e-12), (
            f"floor anti-windup failed at step {i}: q_trim={meta['q_trim']}"
        )

    # Switching to upward command (a_dz = +1.0) resumes normal trim accumulation
    policy.set_action([0.0, 0.0, 1.0, 0.0, -1.0])
    ad.step(10 * dt, q_floor, cxy, 0.0)  # updates _last_a_dz = +1.0
    _, _, _, _, meta_up = ad.step(11 * dt, q_floor, cxy, 0.0)
    assert np.any(meta_up["q_trim"] != 0.0)


def test_P0_real_yaml_integration_smoke():
    rcfg = yaml.safe_load(REAL_CFG_PATH.read_text(encoding="utf-8"))
    rn_cfg = rcfg["runner"]
    _, _, _, _, _, _, ad_chk = make_env_objects()
    assert ad_chk.trim_ki == float(rn_cfg["trim_ki"]) and ad_chk.trim_ki > 0.0
    assert ad_chk.trim_max == float(rn_cfg["trim_max_rad"])
    assert 0.0 < ad_chk.trim_max <= 0.2
    assert ad_chk.grip_off == float(rn_cfg["gripper_offset_rad"])
    assert ad_chk.grip_open_boost == float(rn_cfg.get("gripper_open_boost_rad", 0.0))
    assert 0.0 <= ad_chk.grip_open_boost <= 0.12
    active_run_dir = ROOT / "runs" / rn_cfg["run"]
    active_run_cfg_path = active_run_dir / "run_config.yaml"
    active_policy_path = active_run_dir / f"policy_{rn_cfg['which']}.zip"
    assert active_run_cfg_path.is_file(), f"missing active run_config: {active_run_cfg_path}"
    assert active_policy_path.is_file(), f"missing active policy: {active_policy_path}"
    assert rn_cfg["freeze_vision_dist_m"] == 0.045
    assert rn_cfg["freeze_vision_max_z_m"] == 0.075
    assert math.isclose(float(rn_cfg["grasp_jaw_contact_offset_m"]), -0.0055, abs_tol=1e-9)
    assert rn_cfg["close_hold_q_rad"] == 0.16
    assert rn_cfg["floor_anti_windup_z_m"] == 0.012
    assert rn_cfg["require_cube_on_start"] is True
    assert rn_cfg["recovery_enabled"] is True
    assert len(CSV_HEADER) == 46 and list(CSV_HEADER[37:41]) == [
        "recovery_reason", "grasp_obs_remap", "grasp_hold_clamp", "grasp_obs_recenter"]

    cfg = yaml.safe_load(active_run_cfg_path.read_text(encoding="utf-8"))
    eff_rn = select_runner_cfg(rn_cfg, cfg)
    c = cfg["control"]
    kin = ArmKinematics(
        model_path=scene_path(cfg),
        iterations=c["ik_iterations"],
        damping=c["ik_damping"],
        orientation_weight=c["ik_orientation_weight"],
    )
    policy = FakePolicy(action=[0.0, 0.0, 0.0, 0.0, 1.0])
    core = PolicyCore(cfg, kin, policy)
    q_ready = runner_ready_pose(cfg, kin, eff_rn)
    if str(c.get("approach", "down")) == "front_tilt":
        _, rot_r = kin.site_pose(q_ready)
        assert abs(kin.pitch_of(rot_r) - float(cfg["robot"]["ready_pitch_deg"])) < 1.0
        assert abs(float(q_ready[ROLL_INDEX])) > 1.0
    else:
        assert abs(float(q_ready[ROLL_INDEX]) - 1.5708) < 1e-3
    adapter = RealRunnerAdapter(core, kin, q_ready, eff_rn)
    wrapper = RecoveryWrapper(adapter, eff_rn)
    wrapper.reset()

    dt = core.dt
    cxy = np.array([0.30, 0.0])
    # Trigger empty_close (q_gripper=-0.09 < grasp_detect for >= 0.3s)
    q_empty = q_ready.copy()
    q_empty[GRIPPER_INDEX] = -0.09
    saw_open = False
    for i in range(10):
        _, _, _, info, meta = wrapper.step(i * dt, q_empty, cxy, 0.0)
        for k in ("vision_frozen", "hold_close", "q_trim", "recovery_state", "recovery_count", "recovery_trigger"):
            assert k in meta
        for k in ("cube_est", "grasped_est", "ik_error", "grasp_point"):
            assert k in info
        if meta["recovery_state"] == "OPEN":
            saw_open = True
            assert meta["recovery_count"] == 1
            assert meta["recovery_trigger"] == "empty_close"
            break
    assert saw_open, "RecoveryWrapper did not enter OPEN on empty_close"


# ---------------------------------------------------------------------- Approach Guard (AG1~AG4)
AG_Z = 0.042
AG_CUBE = np.array([0.30, 0.0])


def _ag_setup(rn_overrides: dict | None, gp_meas, action):
    _, rn, kin, policy, core, q_ready, ad = make_env_objects(rn_overrides=rn_overrides, action=action)
    q_meas, err = kin.solve(q_ready, list(gp_meas))
    assert err < 1e-3, f"setup IK error {err}"
    return rn, kin, policy, core, q_ready, ad, q_meas


def test_AG1_guard_off_by_default_identical_output():
    action = [1.0, 0.0, -1.0, 0.0, -1.0]
    rn, kin, policy, core, q_ready, ad, q_meas = _ag_setup(BASELINE_SMOOTH_OFF, [0.285, 0.0, 0.040], action)
    rn_nokey = {k: v for k, v in rn.items() if not k.startswith("approach_guard")}
    ad = RealRunnerAdapter(core, kin, q_ready, rn_nokey)
    assert ad.approach_guard_z == 0.0
    dt = core.dt
    for i in range(4):
        q_raw, _ = core.mapper(np.asarray(action), q_meas)
        q_cmd, q_tgt, _, _, meta = ad.step(i * dt, q_meas, AG_CUBE, 0.0)
        assert meta["approach_guard"] is False
        assert np.array_equal(q_tgt, q_raw), "guard off must leave core target untouched"
        assert np.allclose(q_cmd[:5], q_tgt[:5] + meta["q_trim"][:5], atol=1e-12)


def test_AG2_guard_raises_target_z_keeps_xy_when_offset():
    action = [1.0, 0.0, -1.0, 0.0, -1.0]
    ag_base = {
        **BASELINE_SMOOTH_OFF,
        "approach_guard_z_m": AG_Z,
        "approach_guard_rearm_xy_m": 0.008,
        "approach_guard_z_slew_m": 0.0,
    }
    _, kin, _, core, _, ad, q_meas = _ag_setup(ag_base, [0.285, 0.0, 0.040], action)
    q_raw, _ = core.mapper(np.asarray(action), q_meas)
    gp_raw = kin.fk(q_raw)["grasp_point"]
    assert gp_raw[2] < AG_Z - 0.005, f"policy target z must be below guard, got {gp_raw[2]}"
    _, q_tgt, _, _, meta = ad.step(0.0, q_meas, AG_CUBE, 0.0)
    gp_g = kin.fk(q_tgt)["grasp_point"]
    assert meta["approach_guard"] is True and meta["approach_guard_ik_fail"] is False
    assert abs(gp_g[2] - AG_Z) <= 1e-3, f"guarded z {gp_g[2]} != {AG_Z}"
    assert np.all(np.abs(gp_g[:2] - gp_raw[:2]) <= 1e-3), f"xy changed {gp_g[:2]} vs {gp_raw[:2]}"
    assert q_tgt[GRIPPER_INDEX] == q_raw[GRIPPER_INDEX] and q_tgt[4] == q_raw[4]
    # trim 기대값(q_exp_prev)도 가드된 목표 기준
    assert np.allclose(ad.q_exp_prev, q_meas[:5] + np.clip(q_tgt[:5] - q_meas[:5], -ad.step_lim_arm, ad.step_lim_arm))
    print(f"  [AG2] raw_gp={np.round(gp_raw, 4).tolist()} guarded_gp={np.round(gp_g, 4).tolist()} "
          f"ik_err_mm={meta['approach_guard_ik_err'] * 1000:.2f}")


def test_AG3_guard_inactive_when_within_xy_threshold():
    action = [0.0, 0.0, -1.0, 0.0, -1.0]
    ag_base = {
        **BASELINE_SMOOTH_OFF,
        "approach_guard_z_m": AG_Z,
        "approach_guard_rearm_xy_m": 0.008,
        "approach_guard_z_slew_m": 0.0,
    }
    _, kin, _, core, _, ad, q_meas = _ag_setup(ag_base, [0.297, 0.0, 0.040], action)
    q_raw, _ = core.mapper(np.asarray(action), q_meas)
    assert kin.fk(q_raw)["grasp_point"][2] < AG_Z
    _, q_tgt, _, _, meta = ad.step(0.0, q_meas, AG_CUBE, 0.0)
    assert meta["approach_guard"] is False
    assert np.array_equal(q_tgt, q_raw)


def test_AG4_guard_inactive_when_gripper_commanded_closed():
    action = [1.0, 0.0, -1.0, 0.0, 1.0]
    ag_base = {
        **BASELINE_SMOOTH_OFF,
        "approach_guard_z_m": AG_Z,
        "approach_guard_rearm_xy_m": 0.008,
        "approach_guard_z_slew_m": 0.0,
        "close_hold_q_rad": None,
    }
    _, kin, _, core, _, ad, q_meas = _ag_setup(ag_base, [0.285, 0.0, 0.040], action)
    q_raw, _ = core.mapper(np.asarray(action), q_meas)
    assert kin.fk(q_raw)["grasp_point"][2] < AG_Z
    _, q_tgt, _, _, meta = ad.step(0.0, q_meas, AG_CUBE, 0.0)
    assert core.grip_closed_cmd is True
    assert meta["approach_guard"] is False
    assert np.array_equal(q_tgt, q_raw)


# ---------------------------------------------------------------------- Grasp obs remap (GR1~GR5)
# real.yaml 의 현장 설정값(recenter/roll window/smoothing ON)과 무관하게 '기본 OFF' 기준선을 고정한다.
GR_ON = {"grasp_obs_remap_enabled": True, "close_hold_q_rad": None, "trim_ki": 0.0,
         "grasp_obs_recenter_enabled": False, "grasp_roll_window_rad": 0.0,
         **BASELINE_SMOOTH_OFF}


def _gr_setup(rn_overrides):
    _, _, kin, policy, core, q_ready, ad = make_env_objects(rn_overrides=rn_overrides, action=[0.0, 0.0, 0.0, 0.0, 1.0])
    seen = []

    def fn(obs):
        seen.append(float(obs[GRIPPER_INDEX]))
        return np.array([0.0, 0.0, 0.0, 0.0, 1.0])

    policy.set_fn(fn)
    return kin, policy, core, q_ready, ad, seen


def _q_with_grip(q_ready, g):
    q = q_ready.copy()
    q[GRIPPER_INDEX] = g
    return q


def test_GR1_remap_off_by_default_identical():
    kin, policy, core, q_ready, ad, seen = _gr_setup({"close_hold_q_rad": None, "grasp_obs_remap_enabled": False})
    assert ad.grasp_obs_remap_enabled is False
    for i in range(20):
        q = _q_with_grip(q_ready, 0.172)
        q_raw, _ = core.mapper(np.array([0.0, 0.0, 0.0, 0.0, 1.0]), q)
        _, q_tgt, _, info, meta = ad.step(i * core.dt, q, AG_CUBE, 0.0)
        assert meta["grasp_obs_remap"] is False and np.array_equal(q_tgt, q_raw)
        assert float(info["obs"][GRIPPER_INDEX]) == np.float32(0.172)
    assert all(abs(v - 0.172) < 1e-6 for v in seen)


def test_GR2_remap_engages_after_stall_policy_only():
    kin, policy, core, q_ready, ad, seen = _gr_setup({**GR_ON, "close_hold_q_rad": 0.16, "trim_ki": 0.5})
    dt = core.dt
    q = _q_with_grip(q_ready, 0.172)
    metas = []
    for i in range(10):
        _, _, _, info, meta = ad.step(i * dt, q, AG_CUBE, 0.0)
        metas.append(meta)
    n_stall = int(np.ceil(ad.grasp_obs_stall_s / dt))
    # tick0: open->closed cmd; stall timer starts at tick1, engages after n_stall more steady ticks
    first_on = next(i for i, m in enumerate(metas) if m["grasp_obs_remap"])
    assert first_on == 1 + n_stall, (first_on, n_stall)
    assert abs(seen[-1] - 0.02) < 1e-6 and abs(seen[0] - 0.172) < 1e-6
    assert abs(float(info["obs"][GRIPPER_INDEX]) - 0.02) < 1e-6
    # grasp detection / estimator / close-hold see the real q
    assert bool(info["grasped_est"]) is True
    assert ad.close_last_g == 0.172


def test_GR3_empty_close_never_remapped():
    _, _, core, q_ready, ad, seen = _gr_setup(GR_ON)
    for i in range(20):
        _, _, _, _, meta = ad.step(i * core.dt, _q_with_grip(q_ready, -0.08), AG_CUBE, 0.0)
        assert meta["grasp_obs_remap"] is False
    assert all(abs(v + 0.08) < 1e-6 for v in seen)


def test_GR4_transient_through_band_not_remapped():
    _, _, core, q_ready, ad, seen = _gr_setup(GR_ON)
    g = 0.45
    for i in range(20):
        _, _, _, _, meta = ad.step(i * core.dt, _q_with_grip(q_ready, g), AG_CUBE, 0.0)
        assert meta["grasp_obs_remap"] is False, f"step {i} g={g}"
        g -= 0.03                           # 0.03 rad/tick closing, passes 0.30..0.10 without stalling


def test_GR5_open_command_and_slip_disengage():
    _, policy, core, q_ready, ad, seen = _gr_setup(GR_ON)
    dt = core.dt
    q = _q_with_grip(q_ready, 0.172)
    for i in range(10):
        _, _, _, _, meta = ad.step(i * dt, q, AG_CUBE, 0.0)
    assert meta["grasp_obs_remap"] is True
    # slip: q drops below band toward empty -> immediate off
    _, _, _, _, meta = ad.step(10 * dt, _q_with_grip(q_ready, 0.05), AG_CUBE, 0.0)
    assert meta["grasp_obs_remap"] is False and abs(seen[-1] - 0.05) < 1e-6
    for i in range(11, 20):
        _, _, _, _, meta = ad.step(i * dt, q, AG_CUBE, 0.0)
    assert meta["grasp_obs_remap"] is True
    # open command: next tick disengages
    policy.set_fn(lambda o: (seen.append(float(o[GRIPPER_INDEX])), np.array([0.0, 0.0, 0.0, 0.0, -1.0]))[1])
    ad.step(20 * dt, q, AG_CUBE, 0.0)        # this tick's policy decides to open
    _, _, _, _, meta = ad.step(21 * dt, q, AG_CUBE, 0.0)
    assert meta["grasp_obs_remap"] is False and abs(seen[-1] - 0.172) < 1e-6
    # reset clears
    for i in range(22, 32):
        ad.step(i * dt, q, AG_CUBE, 0.0)
    ad.reset()
    assert ad.grasp_obs_active is False and ad.grasp_obs_stall_acc == 0.0


def test_GR6_recovery_empty_close_sees_real_q_with_remap_on():
    rcfg = yaml.safe_load(REAL_CFG_PATH.read_text(encoding="utf-8"))
    rn_cfg = {**rcfg["runner"], "grasp_obs_remap_enabled": True}
    _, _, kin, policy, core, q_ready, ad = make_env_objects(rn_overrides=rn_cfg, action=[0.0, 0.0, 0.0, 0.0, 1.0])
    wrapper = RecoveryWrapper(ad, rn_cfg)
    wrapper.reset()
    q = _q_with_grip(q_ready, 0.172)
    for i in range(10):                      # stalled on cube -> remap on, no recovery
        _, _, _, _, meta = wrapper.step(i * core.dt, q, AG_CUBE, 0.0)
        assert meta["recovery_state"] == "POLICY"
    assert meta["grasp_obs_remap"] is True
    saw_open = False
    for i in range(10, 30):                  # cube slips out -> real q -0.09 -> empty_close
        _, _, _, _, meta = wrapper.step(i * core.dt, _q_with_grip(q_ready, -0.09), AG_CUBE, 0.0)
        if meta["recovery_state"] == "OPEN":
            saw_open = meta["recovery_trigger"] == "empty_close"
            break
    assert saw_open


# ---------------------------------------------------------------------- Floor z-aware anti-windup (FZ1)
def test_FZ1_floor_blocks_z_lowering_trim_even_when_moving():
    _, _, kin, policy, core, q_ready, ad = make_env_objects(
        rn_overrides={"close_hold_q_rad": None, "approach_guard_z_m": 0.0}, action=[0.0, 0.0, 0.0, 0.0, 1.0])
    q_floor, err = kin.solve(q_ready, [0.30, 0.0, 0.008])
    assert err < 1e-3 and kin.fk(q_floor)["grasp_point"][2] <= ad.floor_anti_windup_z_m
    eps = 1e-3
    qd = q_floor.copy()
    qd[2] += eps
    dz_elb = (kin.fk(qd)["grasp_point"][2] - kin.fk(q_floor)["grasp_point"][2]) / eps
    assert dz_elb < 0.0                      # elbow + lowers gp_z at this pose
    dt = core.dt
    for sign, expect_grow in ((+1.0, False), (-1.0, True)):
        ad.reset()
        for i in range(6):
            q_m = q_floor.copy()
            q_m[0] += 0.002 * i              # arm keeps creeping (pan) -> old stationary block inactive
            ad.step(i * dt, q_m, AG_CUBE, 0.0)
            ad.q_exp_prev = q_m[:5].copy()
            ad.q_exp_prev[2] += sign * 0.03  # elbow shortfall in the given direction
        lowers = sign * dz_elb < 0.0
        assert lowers == (not expect_grow)
        if expect_grow:
            assert ad.q_trim[2] * sign > 0.0, ad.q_trim
        else:
            assert ad.q_trim[2] == 0.0, ad.q_trim
    # rewind toward zero still allowed in the z-lowering direction
    ad.reset()
    ad.q_trim[2] = -0.05
    ad.q_exp_prev = q_floor[:5].copy()
    ad.q_exp_prev[2] += 0.03
    ad.step(0.0, q_floor, AG_CUBE, 0.0)
    assert -0.05 < ad.q_trim[2] < 0.0


# ---------------------------------------------------------------------- Joint limit margin / grip hold clamp
def test_JL1_raw_clipped_inside_arm_io_limits_with_margin():
    _, _, kin, _, _, q_ready, ad = make_env_objects()
    d = yaml.safe_load((ROOT / "jetson_ws/src/termproject_hw/config/joints.yaml").read_text(encoding="utf-8"))["limit_rad"]
    m = ad.joint_limit_margin
    assert m == 0.002
    for i, n in enumerate(JOINT_NAMES):
        for side in (0, 1):
            q = q_ready.copy()
            q[i] = kin.ranges[i, side]
            raw = ad.policy_to_raw_q(q)
            assert d[n][0] + m - 1e-12 <= raw[i] <= d[n][1] - m + 1e-12, (n, side, raw[i])
    q = q_ready.copy()
    q[3] = kin.ranges[3, 1]
    assert ad.policy_to_raw_q(q)[3] <= 1.65806 - 0.002 + 1e-12


def test_JL2_margin_key_configurable():
    _, _, kin, _, _, q_ready, ad = make_env_objects(rn_overrides={"joint_limit_margin_rad": 0.01})
    q = q_ready.copy()
    q[3] = kin.ranges[3, 1]
    assert math.isclose(ad.policy_to_raw_q(q)[3], 1.65806 - 0.01, abs_tol=1e-9)


def test_HC1_hold_clamp_when_engaged_and_not_otherwise():
    kin, policy, core, q_ready, ad, seen = _gr_setup(GR_ON)
    sq = ad.grasp_hold_squeeze              # real.yaml owns the value (0.08 -> 0.04 on 12/07)
    assert ad.grip_off == 0.07 and 0.0 < sq <= 0.08
    q_meas = _q_with_grip(q_ready, 0.172)
    q_cmd_pol = q_ready.copy()
    q_cmd_pol[GRIPPER_INDEX] = -0.10
    # not engaged: old behavior (policy cmd + offset)
    raw = ad.policy_to_raw_q(q_cmd_pol, q_meas_pol=q_meas, step_limit=1.0)
    assert math.isclose(raw[GRIPPER_INDEX], -0.10 + 0.07, abs_tol=1e-9)
    # engaged
    ad.grasp_obs_active = True
    raw = ad.policy_to_raw_q(q_cmd_pol, q_meas_pol=q_meas, step_limit=1.0)
    assert math.isclose(raw[GRIPPER_INDEX], (0.172 + 0.07) - sq, abs_tol=1e-9)
    assert raw[GRIPPER_INDEX] < 0.172 + 0.07
    # open command (with boost) unchanged while flag still set
    q_open = q_ready.copy()
    q_open[GRIPPER_INDEX] = 0.5
    raw = ad.policy_to_raw_q(q_open, q_meas_pol=q_meas, step_limit=1.0)
    assert math.isclose(raw[GRIPPER_INDEX], 0.5 + 0.07 + ad.grip_open_boost, abs_tol=1e-9)


def test_HC2_meta_flag_through_step():
    kin, policy, core, q_ready, ad, seen = _gr_setup({**GR_ON, "close_hold_q_rad": None})
    q = _q_with_grip(q_ready, 0.172)
    for i in range(10):
        _, _, _, _, meta = ad.step(i * core.dt, q, AG_CUBE, 0.0)
    assert meta["grasp_obs_remap"] is True
    assert "grasp_hold_clamp" in meta and isinstance(meta["grasp_hold_clamp"], bool)


# ---------------------------------------------------------------------- Grasp offset recentre (RC1~RC2)
def _rc_run(rn_overrides, n=12, g=0.172):
    _, _, kin, policy, core, q_ready, ad = make_env_objects(rn_overrides=rn_overrides,
                                                            action=[0.0, 0.0, 0.0, 0.0, 1.0])
    seen = []
    policy.set_fn(lambda o: (seen.append(np.array(o, copy=True)), np.array([0.0, 0.0, 0.0, 0.0, 1.0]))[1])
    q = _q_with_grip(q_ready, g)
    out = []
    for i in range(n):
        q_cmd, q_tgt, action, info, meta = ad.step(i * core.dt, q, AG_CUBE, 0.0)
        out.append((q_cmd, q_tgt, info, meta))
    return ad, seen, out


def test_RC1_recenter_off_by_default_identical():
    ad, seen_def, out_def = _rc_run({**GR_ON, "grasp_jaw_contact_offset_m": 0.0})
    assert ad.grasp_obs_recenter_enabled is False
    _, seen_off, out_off = _rc_run({**GR_ON, "grasp_jaw_contact_offset_m": 0.0, "grasp_obs_recenter_enabled": False})
    for a, b in zip(seen_def, seen_off):
        assert np.array_equal(a, b)
    for (c1, t1, _, m1), (c2, t2, _, m2) in zip(out_def, out_off):
        assert np.array_equal(c1, c2) and np.array_equal(t1, t2) and m1["grasp_obs_recenter"] is False


def test_RC2_recenter_zeroes_cube_rel_xy_only_when_engaged():
    _, seen_ref, out_ref = _rc_run({**GR_ON, "grasp_jaw_contact_offset_m": 0.0})                                  # remap only
    ad, seen_rc, out_rc = _rc_run({**GR_ON, "grasp_jaw_contact_offset_m": 0.0, "grasp_obs_recenter_enabled": True})
    assert ad.grasp_obs_recenter_enabled is True
    n_on = 0
    for i, ((_, _, info_r, m_r), (_, _, info_c, m_c)) in enumerate(zip(out_ref, out_rc)):
        assert m_r["grasp_obs_remap"] == m_c["grasp_obs_remap"]
        o_ref, o_rc = seen_ref[i], seen_rc[i]
        if m_c["grasp_obs_remap"]:
            n_on += 1
            assert m_c["grasp_obs_recenter"] is True
            assert np.all(o_rc[16:18] == 0.0) and abs(float(o_rc[GRIPPER_INDEX]) - 0.02) < 1e-6
            assert np.any(o_ref[16:18] != 0.0)                                # offset existed before patch
            mask = np.ones(o_rc.shape[0], dtype=bool)
            mask[16:18] = False
            assert np.array_equal(o_rc[mask], o_ref[mask])                    # z, abs cube, goal, margin unchanged
            assert np.array_equal(info_c["obs"], o_rc)
            # estimator / logs untouched
            assert np.array_equal(info_c["cube_est"], info_r["cube_est"])
        else:
            assert m_c["grasp_obs_recenter"] is False and np.array_equal(o_rc, o_ref)
    assert n_on > 0
    assert len(out_rc[0][3]) and "grasp_obs_recenter" in out_rc[0][3]


# ---------------------------------------------------------------------- Wrist-roll window while grasped (RW1~RW2)
RW = math.pi / 4


def test_RW1_roll_clamped_to_window_and_no_trim_windup():
    rn = {**GR_ON, "grasp_roll_window_rad": RW, "trim_ki": 2.0, "trim_max_rad": 0.12, "trim_deadzone_rad": 0.0}
    _, _, kin, policy, core, q_ready, ad = make_env_objects(rn_overrides=rn, action=[0.0, 0.0, 0.0, 0.0, 1.0])
    q = _q_with_grip(q_ready, 0.172)
    r = float(q[4])
    for i in range(10):
        _, _, _, _, meta = ad.step(i * core.dt, q, AG_CUBE, 0.0)
    assert meta["grasp_obs_remap"] is True and ad.grasp_roll_ref == r and meta["grasp_roll_clamp"] is True
    # wrist has turned to r-0.7 and the policy keeps asking for more negative roll (target r-0.7-0.15)
    policy.set_action([0.0, 0.0, 0.0, -1.0, 1.0])
    q2 = q.copy()
    q2[4] = r - 0.7
    raw_tgt, _ = core.mapper(np.array([0.0, 0.0, 0.0, -1.0, 1.0]), q2)
    assert raw_tgt[4] < r - RW                                           # would leave the window unclamped
    for i in range(10, 60):
        q_cmd, q_tgt, _, _, meta = ad.step(i * core.dt, q2, AG_CUBE, 0.0)
        assert q_tgt[4] >= r - RW - 1e-9 and q_cmd[4] >= r - RW - 1e-9, (i, q_tgt[4], q_cmd[4])
        assert ad.q_trim[4] >= -1e-12, ad.q_trim                          # no windup past the edge
    assert abs(q_tgt[4] - (r - RW)) < 1e-9
    # positive side too
    policy.set_action([0.0, 0.0, 0.0, 1.0, 1.0])
    q3 = q.copy()
    q3[4] = r + 0.7
    for i in range(60, 80):
        q_cmd, q_tgt, _, _, _ = ad.step(i * core.dt, q3, AG_CUBE, 0.0)
        assert q_cmd[4] <= r + RW + 1e-9 and ad.q_trim[4] <= 1e-12
    # open command disengages and releases the clamp
    policy.set_action([0.0, 0.0, 0.0, -1.0, -1.0])
    ad.step(80 * core.dt, q2, AG_CUBE, 0.0)
    _, q_tgt, _, _, meta = ad.step(81 * core.dt, q2, AG_CUBE, 0.0)
    assert meta["grasp_obs_remap"] is False and ad.grasp_roll_ref is None and meta["grasp_roll_clamp"] is False
    assert q_tgt[4] < r - RW
    ad.grasp_roll_ref = 0.3
    ad.reset()
    assert ad.grasp_roll_ref is None


def test_RW2_roll_window_off_by_default():
    _, _, kin, policy, core, q_ready, ad = make_env_objects(rn_overrides=GR_ON, action=[0.0, 0.0, 0.0, -1.0, 1.0])
    assert ad.grasp_roll_window == 0.0
    q = _q_with_grip(q_ready, 0.172)
    q[4] -= 0.5
    for i in range(10):
        raw_tgt, _ = core.mapper(np.array([0.0, 0.0, 0.0, -1.0, 1.0]), q)
        _, q_tgt, _, _, meta = ad.step(i * core.dt, q, AG_CUBE, 0.0)
        assert meta["grasp_roll_clamp"] is False and math.isclose(q_tgt[4], raw_tgt[4], abs_tol=1e-12)


# ---------------------------------------------------------------------- V2 Regressions (AG5~AG6, SM1, TJ1, RO1~RO2)
def test_AG5_guard_hysteresis_rearm_threshold():
    rn = {
        **BASELINE_SMOOTH_OFF,
        "approach_guard_z_m": 0.055,
        "approach_guard_xy_m": 0.008,
        "approach_guard_rearm_xy_m": 0.020,
        "approach_guard_z_slew_m": 0.0,
        "trim_ki": 0.0,
    }
    action = [0.0, 0.0, -1.0, 0.0, -1.0]
    _, _, kin, _, core, q_ready, ad = make_env_objects(rn_overrides=rn, action=action)
    dt = core.dt

    def _solve_gp(xyz):
        q, err = kin.solve(q_ready, xyz)
        assert err < 1e-3, f"IK error {err}"
        return q

    # d_xy = 0.015 > 0.008 -> arms guard
    q_15 = _solve_gp([0.285, 0.0, 0.040])
    _, _, _, _, m0 = ad.step(0.0, q_15, AG_CUBE, 0.0)
    assert m0["approach_guard"] is True and ad._approach_guard_released is False

    # d_xy = 0.005 <= 0.008 -> releases guard
    q_05 = _solve_gp([0.295, 0.0, 0.040])
    _, _, _, _, m1 = ad.step(dt, q_05, AG_CUBE, 0.0)
    assert m1["approach_guard"] is False and ad._approach_guard_released is True

    # d_xy = 0.015 <= 0.020 -> stays released (hysteresis)
    _, _, _, _, m2 = ad.step(2 * dt, q_15, AG_CUBE, 0.0)
    assert m2["approach_guard"] is False and ad._approach_guard_released is True

    # d_xy = 0.025 > 0.020 -> rearms guard
    q_25 = _solve_gp([0.275, 0.0, 0.040])
    _, _, _, _, m3 = ad.step(3 * dt, q_25, AG_CUBE, 0.0)
    assert m3["approach_guard"] is True and ad._approach_guard_released is False

    ad.reset()
    assert ad._approach_guard_released is False and ad._prev_guard_z is None


def test_AG6_guard_z_slew_caps_rise_and_release_drop():
    slew = 0.012
    rn = {
        **BASELINE_SMOOTH_OFF,
        "approach_guard_z_m": 0.055,
        "approach_guard_xy_m": 0.008,
        "approach_guard_rearm_xy_m": 0.020,
        "approach_guard_z_slew_m": slew,
        "trim_ki": 0.0,
    }
    action = [0.0, 0.0, -1.0, 0.0, -1.0]
    _, _, kin, _, core, q_ready, ad = make_env_objects(rn_overrides=rn, action=action)
    dt = core.dt

    q_low, err = kin.solve(q_ready, [0.280, 0.0, 0.020])
    assert err < 1e-3
    prev_z = float(kin.fk(q_low)["grasp_point"][2])
    # Activating guard from low Z caps each per-tick Z rise to <= slew + 1e-3
    reached_guard = False
    for i in range(6):
        _, q_tgt, _, _, meta = ad.step(i * dt, q_low, AG_CUBE, 0.0)
        z_now = float(kin.fk(q_tgt)["grasp_point"][2])
        assert meta["approach_guard"] is True
        assert z_now - prev_z <= slew + 1e-3, f"rise {z_now - prev_z:.5f} > {slew}"
        if i == 0:
            assert z_now < 0.055 - 1e-3, "tick 0 should not jump directly to 0.055"
        if abs(z_now - 0.055) <= 1e-3:
            reached_guard = True
        prev_z = z_now
    assert reached_guard, f"guard Z did not reach 0.055, stopped at {prev_z}"

    # Releasing guard when lagging below prev_guard_z caps per-tick Z drop to <= slew + 1e-3
    q_lag_aligned, err = kin.solve(q_ready, [0.298, 0.0, 0.030])
    assert err < 1e-3
    _, q_tgt_rel, _, _, meta_rel = ad.step(6 * dt, q_lag_aligned, AG_CUBE, 0.0)
    z_rel = float(kin.fk(q_tgt_rel)["grasp_point"][2])
    assert meta_rel["approach_guard"] is False and ad._approach_guard_released is True
    assert prev_z - z_rel <= slew + 1e-3, f"release drop {prev_z - z_rel:.5f} > {slew}"
    assert abs((prev_z - z_rel) - slew) <= 1e-3


def test_SM1_target_smoothing_delta_limit_hold_close_and_trim_order():
    rn = {
        "target_smooth_alpha": 0.70,
        "max_arm_target_delta_rad": 0.04,
        "trim_ki": 4.5,
        "trim_max_rad": 0.10,
        "trim_deadzone_rad": 0.002,
        "approach_guard_z_m": 0.0,
        "close_hold_q_rad": 0.16,
    }
    _, _, _, policy, core, q_ready, ad = make_env_objects(rn_overrides=rn, action=[0.0, 0.0, 0.0, -1.0, -1.0])
    dt = core.dt

    # Tick 0: policy commands negative roll (-0.15 rad from 0.0); smoothed & capped to -0.04 rad
    q_cmd0, q_tgt0, _, _, meta0 = ad.step(0.0, q_ready, AG_CUBE, 0.0)
    assert np.allclose(q_cmd0[:5], q_tgt0[:5], atol=1e-12)
    assert float(np.max(np.abs(q_tgt0[:5] - q_ready[:5]))) <= 0.04 + 1e-12

    # Tick 1: large 1-tick policy jump (> 0.15 rad) by shifting q_meas roll + positive roll action
    q_jump = q_ready.copy()
    q_jump[ROLL_INDEX] = 0.15
    policy.set_action([0.0, 0.0, 0.0, 1.0, -1.0])
    q_raw1, _ = core.mapper(np.array([0.0, 0.0, 0.0, 1.0, -1.0]), q_jump)
    assert abs(float(q_raw1[ROLL_INDEX]) - float(q_tgt0[ROLL_INDEX])) > 0.15
    q_cmd1, q_tgt1, _, _, meta1 = ad.step(dt, q_jump, AG_CUBE, 0.0)
    assert float(np.max(np.abs(q_tgt1[:5] - q_tgt0[:5]))) <= 0.04 + 1e-12
    # q_trim is added after smoothing/clamping
    assert np.any(np.abs(meta1["q_trim"][:5]) > 0.0)
    assert np.allclose(q_cmd1[:5], q_tgt1[:5] + meta1["q_trim"][:5], atol=1e-12)

    # Tick 2: hold_close bypasses smoothing and updates _q_target_smooth_prev
    q_hold = q_ready.copy()
    q_hold[ROLL_INDEX] = 0.35  # > 0.15 rad jump from q_tgt1[ROLL_INDEX]
    q_hold[GRIPPER_INDEX] = 0.45  # > close_hold_q_rad 0.16
    policy.set_action([0.0, 0.0, 0.0, 1.0, 1.0])
    q_cmd2, q_tgt2, _, _, meta2 = ad.step(2 * dt, q_hold, AG_CUBE, 0.0)
    assert meta2["hold_close"] is True
    assert abs(float(q_tgt2[ROLL_INDEX]) - float(q_tgt1[ROLL_INDEX])) > 0.15
    assert np.allclose(q_tgt2[:5], q_hold[:5], atol=1e-12)
    assert np.allclose(ad._q_target_smooth_prev, q_hold[:5], atol=1e-12)
    assert np.allclose(q_cmd2[:5], q_tgt2[:5] + meta2["q_trim"][:5], atol=1e-12)


def test_TJ1_trim_max_by_joint_shoulder_lift_vs_elbow_flex():
    rn = {
        **BASELINE_SMOOTH_OFF,
        "trim_ki": 4.5,
        "trim_max_rad": 0.10,
        "trim_max_by_joint": {"shoulder_lift": 0.14},
        "trim_deadzone_rad": 0.002,
        "approach_guard_z_m": 0.0,
    }
    _, _, _, _, core, q_ready, ad = make_env_objects(rn_overrides=rn, action=[0.0, 0.0, 1.0, 0.0, -1.0])
    dt = core.dt
    lift_idx = JOINT_NAMES.index("shoulder_lift")
    elbow_idx = JOINT_NAMES.index("elbow_flex")

    for i in range(200):
        _, _, _, _, meta = ad.step(i * dt, q_ready, AG_CUBE, 0.0)

    assert math.isclose(abs(float(meta["q_trim"][lift_idx])), 0.14, abs_tol=1e-12), meta["q_trim"]
    assert math.isclose(abs(float(meta["q_trim"][elbow_idx])), 0.10, abs_tol=1e-12), meta["q_trim"]


def test_RO1_grasp_roll_offset_ready_and_virtual_obs():
    cfg = yaml.safe_load(RUN_CFG_PATH.read_text(encoding="utf-8"))
    rcfg = yaml.safe_load(REAL_CFG_PATH.read_text(encoding="utf-8"))
    _, _, kin, _, _, _, _ = make_env_objects()

    for off in (1.5708, -1.5708):
        rn_off = {
            **rcfg["runner"],
            **BASELINE_SMOOTH_OFF,
            "grasp_roll_offset_rad": off,
            "trim_ki": 0.0,
            "approach_guard_z_m": 0.0,
            "close_hold_q_rad": None,
        }
        q_ready_off = runner_ready_pose(cfg, kin, rn_off)
        assert abs(float(q_ready_off[ROLL_INDEX]) - off) < 1e-4
        gp_ready = kin.fk(q_ready_off)["grasp_point"]
        assert float(np.linalg.norm(gp_ready - np.asarray(cfg["robot"]["ready_tcp_xyz"]))) < 2e-3

        obs_raw = PolicyCore(cfg, kin, FakePolicy()).observe(q_ready_off, AG_CUBE, 0.0)
        q_same_arm = q_ready_off.copy()
        q_same_arm[ROLL_INDEX] = 0.0
        obs_same = PolicyCore(cfg, kin, FakePolicy()).observe(q_same_arm, AG_CUBE, 0.0)

        core_off = PolicyCore(cfg, kin, FakePolicy(action=[0.0, 0.0, 0.0, 0.0, -1.0]))
        ad_off = RealRunnerAdapter(core_off, kin, q_ready_off, rn_off)

        seen_obs = []
        core_off.model.set_fn(lambda o: (seen_obs.append(np.array(o, copy=True)), np.array([0.0, 0.0, 0.0, 0.0, -1.0]))[1])
        _, q_tgt_off, _, info_off, _ = ad_off.step(0.0, q_ready_off, AG_CUBE, 0.0)

        assert abs(float(seen_obs[0][ROLL_INDEX])) < 1e-4, f"virtual roll obs={seen_obs[0][ROLL_INDEX]}"
        assert abs(float(info_off["obs"][ROLL_INDEX])) < 1e-4
        assert np.allclose(seen_obs[0][9:11], -obs_raw[9:11], atol=1e-4)
        assert np.allclose(seen_obs[0][9:11], obs_same[9:11], atol=1e-4)
        assert np.allclose(info_off["grasp_point"], gp_ready, atol=1e-9)
        assert abs(float(q_tgt_off[ROLL_INDEX]) - off) < 1e-4


def test_RO2_grasp_roll_window_around_offset():
    cfg = yaml.safe_load(RUN_CFG_PATH.read_text(encoding="utf-8"))
    rcfg = yaml.safe_load(REAL_CFG_PATH.read_text(encoding="utf-8"))
    win = float(rcfg["runner"]["grasp_roll_window_rad"])

    for off in (1.5708, -1.5708):
        rn = {
            **rcfg["runner"],
            **GR_ON,
            "grasp_roll_offset_rad": off,
            "grasp_roll_window_rad": win,
            "trim_ki": 2.0,
            "trim_max_rad": 0.12,
            "trim_deadzone_rad": 0.0,
        }
        c = cfg["control"]
        kin = ArmKinematics(
            DEFAULT_MODEL,
            iterations=c["ik_iterations"],
            damping=c["ik_damping"],
            orientation_weight=c["ik_orientation_weight"],
        )
        policy = FakePolicy(action=[0.0, 0.0, 0.0, 0.0, 1.0])
        core = PolicyCore(cfg, kin, policy)
        q_ready_off = runner_ready_pose(cfg, kin, rn)
        ad = RealRunnerAdapter(core, kin, q_ready_off, rn)

        q = _q_with_grip(q_ready_off, 0.172)
        for i in range(10):
            _, _, _, _, meta = ad.step(i * core.dt, q, AG_CUBE, 0.0)
        assert meta["grasp_obs_remap"] is True and meta["grasp_roll_clamp"] is True
        ref = ad.grasp_roll_ref
        assert ref is not None and abs(ref - off) < 1e-4
        assert -2.74 <= ref - win and ref + win <= 2.84

        # Negative and positive edge clamping stay within [ref - win, ref + win] and [-2.74, +2.84]
        policy.set_action([0.0, 0.0, 0.0, -1.0, 1.0])
        q_neg = q.copy()
        q_neg[ROLL_INDEX] = ref - 0.70
        for i in range(10, 30):
            q_cmd, q_tgt, _, _, _ = ad.step(i * core.dt, q_neg, AG_CUBE, 0.0)
            assert ref - win - 1e-9 <= q_tgt[ROLL_INDEX] <= ref + win + 1e-9
            assert -2.74 <= q_cmd[ROLL_INDEX] <= 2.84

        policy.set_action([0.0, 0.0, 0.0, 1.0, 1.0])
        q_pos = q.copy()
        q_pos[ROLL_INDEX] = ref + 0.70
        for i in range(30, 50):
            q_cmd, q_tgt, _, _, _ = ad.step(i * core.dt, q_pos, AG_CUBE, 0.0)
            assert ref - win - 1e-9 <= q_tgt[ROLL_INDEX] <= ref + win + 1e-9
            assert -2.74 <= q_cmd[ROLL_INDEX] <= 2.84


# ---------------------------------------------------------------------- Place/Release Fixes (FZ2, OH1, ES1, OB1)
def test_OB1_new_place_release_keys_default_off_backward_compat():
    cfg = yaml.safe_load(RUN_CFG_PATH.read_text(encoding="utf-8"))
    rcfg = yaml.safe_load(REAL_CFG_PATH.read_text(encoding="utf-8"))
    rn_real = dict(rcfg["runner"])
    assert rn_real["joint_limit_margin_rad"] == 0.002
    assert rn_real["grasp_roll_offset_rad"] == 0.0
    assert rn_real["floor_anti_windup_goal_z_m"] == 0.007
    assert rn_real["open_hold_q_rad"] == 0.40
    assert rn_real["open_hold_max_s"] == 0.85
    assert rn_real["open_hold_goal_r_m"] == 0.035
    assert rn_real["open_hold_max_z_m"] == 0.016
    assert rn_real["release_open_thresh"] == -0.15
    assert rn_real["release_latch_enabled"] is True
    assert rn_real["release_settle_s"] == 0.15
    assert rn_real["estimator_resight_guard"] is True

    legacy_rn = {
        k: v for k, v in rn_real.items()
        if k not in (
            "floor_anti_windup_goal_z_m",
            "open_hold_q_rad",
            "open_hold_max_s",
            "open_hold_goal_r_m",
            "open_hold_max_z_m",
            "release_open_thresh",
            "release_latch_enabled",
            "release_settle_s",
            "estimator_resight_guard",
        )
    }
    c = cfg["control"]
    kin = ArmKinematics(
        DEFAULT_MODEL,
        iterations=c["ik_iterations"],
        damping=c["ik_damping"],
        orientation_weight=c["ik_orientation_weight"],
    )
    core = PolicyCore(cfg, kin, FakePolicy())
    ad_legacy = RealRunnerAdapter(core, kin, ready_pose(cfg, kin), legacy_rn)
    assert ad_legacy.floor_anti_windup_goal_z_m is None
    assert ad_legacy.open_hold_q is None
    assert ad_legacy.release_latch_enabled is False
    assert ad_legacy.estimator_resight_guard is False
    _, _, _, _, meta = ad_legacy.step(0.0, ready_pose(cfg, kin), AG_CUBE, 0.0)
    assert meta["hold_open"] is False and meta["release_latched"] is False


def _solve_pose(kin: ArmKinematics, q_seed: np.ndarray, xyz) -> np.ndarray:
    q_cur = q_seed.copy()
    for _ in range(3):
        q_cur, err = kin.solve(q_cur, xyz)
    assert err < 1e-3, f"IK failed for {xyz}: err={err}"
    return q_cur


def test_FZ2_goal_gated_floor_anti_windup():
    rn_base = {
        **BASELINE_SMOOTH_OFF,
        "close_hold_q_rad": None,
        "approach_guard_z_m": 0.0,
        "open_hold_q_rad": None,
        "release_latch_enabled": False,
        "floor_anti_windup_z_m": 0.012,
        "floor_anti_windup_goal_z_m": 0.007,
        "trim_ki": 4.5,
        "trim_deadzone_rad": 0.0,
    }
    _, _, kin, policy, core, q_ready, ad = make_env_objects(
        rn_overrides=rn_base, action=[0.0, 0.0, -1.0, 0.0, 1.0],
    )
    dt = core.dt

    # 1) Off-goal (0.30, 0.0) at gp_z=0.010 even with grasped_est=True -> blocked at 0.012
    q_off = _solve_pose(kin, q_ready, [0.30, 0.0, 0.010])
    assert 0.007 < kin.fk(q_off)["grasp_point"][2] <= 0.012
    q_off[GRIPPER_INDEX] = 0.10
    c_off = np.array([0.30, 0.0])
    for i in range(6):
        _, _, _, info, meta = ad.step(i * dt, q_off, c_off, 0.0)
    assert bool(info["grasped_est"]) is True
    assert np.allclose(meta["q_trim"], 0.0, atol=1e-12)

    # 2) At goal (0.39, 0.0) at gp_z=0.010 while NOT grasped (open grip=0.50) -> still blocked at 0.012
    ad.reset()
    policy.set_action([0.0, 0.0, -1.0, 0.0, -1.0])
    q_goal_open = _solve_pose(kin, q_ready, [0.39, 0.0, 0.010])
    assert 0.007 < kin.fk(q_goal_open)["grasp_point"][2] <= 0.012
    q_goal_open[GRIPPER_INDEX] = 0.50
    c_goal = np.array([0.39, 0.0])
    for i in range(6):
        _, _, _, info, meta = ad.step(i * dt, q_goal_open, c_goal, 0.0)
    assert bool(info["grasped_est"]) is False
    assert np.allclose(meta["q_trim"], 0.0, atol=1e-12)

    # 3) At goal (0.39, 0.0) at gp_z=0.010 while grasped_est=True -> relaxes floor to 0.007, trim accumulates!
    ad.reset()
    policy.set_action([0.0, 0.0, -1.0, 0.0, 1.0])
    q_goal_gr = q_goal_open.copy()
    q_goal_gr[GRIPPER_INDEX] = 0.10
    for i in range(6):
        _, _, _, info, meta = ad.step(i * dt, q_goal_gr, c_goal, 0.0)
    assert bool(info["grasped_est"]) is True
    assert float(np.max(np.abs(meta["q_trim"]))) > 1e-3, f"expected downward trim at goal z=0.010, got {meta['q_trim']}"


def test_OH1_goal_gated_open_hold_and_release_latch():
    rn_oh = {
        **BASELINE_SMOOTH_OFF,
        "close_hold_q_rad": None,
        "approach_guard_z_m": 0.0,
        "trim_ki": 0.0,
        "grasp_obs_remap_enabled": True,
        "grasp_obs_stall_s": 0.10,
        "grasp_obs_recenter_enabled": True,
        "open_hold_q_rad": 0.40,
        "open_hold_max_s": 0.85,
        "open_hold_goal_r_m": 0.035,
        "open_hold_max_z_m": 0.016,
        "release_open_thresh": -0.15,
        "release_latch_enabled": True,
        "release_settle_s": 0.15,
        "estimator_resight_guard": True,
    }
    _, _, kin, policy, core, q_ready, ad = make_env_objects(
        rn_overrides=rn_oh, action=[0.0, 0.0, 0.0, 0.0, 1.0],
    )
    dt = core.dt

    # Establish grasp off-goal (0.30, 0.0, 0.035) and check mid-air/off-goal open does NOT trigger open_hold/latch
    q_air = _solve_pose(kin, q_ready, [0.30, 0.0, 0.035])
    q_air[GRIPPER_INDEX] = 0.172
    c_off = np.array([0.30, 0.0])
    t = 0.0
    for _ in range(5):
        _, _, _, _, meta = ad.step(t, q_air, c_off, 0.0)
        t += dt
    assert meta["grasp_obs_remap"] is True
    policy.set_action([0.0, 0.0, -1.0, 0.0, -1.0])
    _, _, _, _, meta_mid = ad.step(t, q_air, c_off, 0.0)
    assert meta_mid["hold_open"] is False and meta_mid["release_latched"] is False

    # Move into release zone at goal (0.39, 0.0, 0.012), re-establish grasp
    ad.reset()
    policy.set_action([0.0, 0.0, 0.0, 0.0, 1.0])
    q_goal = _solve_pose(kin, q_ready, [0.39, 0.0, 0.012])
    q_goal[GRIPPER_INDEX] = 0.172
    c_goal = np.array([0.39, 0.0])
    t = 0.0
    for _ in range(5):
        _, _, _, _, meta = ad.step(t, q_goal, c_goal, 0.0)
        t += dt
    assert meta["grasp_obs_remap"] is True and ad.grasp_obs_active is True

    # Trigger intentional release (dx=+1.0, dz=+1.0, a_grip=-0.5 <= -0.15)
    policy.set_action([1.0, 0.0, 1.0, 0.0, -0.5])
    _, q_tgt, act, _, meta = ad.step(t, q_goal, c_goal, 0.0)
    t += dt
    assert meta["hold_open"] is True and meta["release_latched"] is True
    assert meta["grasp_obs_remap"] is False and meta["grasp_obs_recenter"] is False
    assert np.allclose(q_tgt[:5], q_goal[:5], atol=1e-12)
    assert abs(float(q_tgt[GRIPPER_INDEX]) - core.mapper.g_open) < 1e-12
    assert core.grip_closed_cmd is False

    # Policy flickers a_grip back positive (+0.8): latch forces a_grip=-1.0 & keeps arm held while q_grip=0.25 < 0.40
    policy.set_action([1.0, 0.0, 1.0, 0.0, 0.8])
    q_opening = q_goal.copy()
    q_opening[GRIPPER_INDEX] = 0.25
    _, q_tgt2, act2, _, meta2 = ad.step(t, q_opening, c_goal, 0.0)
    t += dt
    assert meta2["hold_open"] is True and meta2["release_latched"] is True
    assert act2[4] == -1.0 and core.grip_closed_cmd is False
    assert np.allclose(q_tgt2[:5], q_goal[:5], atol=1e-12)

    # Jaw clears >= 0.40 -> hold_open drops immediately, release_latched clears after release_settle_s (0.15s)
    q_cleared = q_goal.copy()
    q_cleared[GRIPPER_INDEX] = 0.42
    _, _, _, _, meta3 = ad.step(t, q_cleared, c_goal, 0.0)
    assert meta3["hold_open"] is False and meta3["release_latched"] is True
    for k in range(3):
        t += dt
        _, _, _, _, meta_s = ad.step(t, q_cleared, c_goal, 0.0)
    assert meta_s["release_latched"] is False

    # A stalled jaw times out the arm hold, but must not authorize a new close.
    ad.reset()
    policy.set_action([0.0, 0.0, 0.0, 0.0, 1.0])
    t = 0.0
    for _ in range(5):
        ad.step(t, q_goal, c_goal, 0.0)
        t += dt
    policy.set_action([0.0, 0.0, 0.0, 0.0, -0.5])
    saw_hold = False
    for _ in range(25):
        _, _, _, _, mt = ad.step(t, q_goal, c_goal, 0.0)
        if mt["hold_open"]:
            saw_hold = True
        t += dt
    assert saw_hold and mt["hold_open"] is False and mt["release_latched"] is True
    assert mt["release_state"] == "open_timeout" and ad.release_done_t is None
    ad.reset()
    assert ad.open_hold_t0 is None and ad.release_latched is False and ad._was_grasped_for_open is False


def test_ES1_estimator_resight_guard_suppresses_during_opening():
    rn_es = {
        **BASELINE_SMOOTH_OFF,
        "freeze_vision_dist_m": 0.0,
        "close_hold_q_rad": None,
        "approach_guard_z_m": 0.0,
        "trim_ki": 0.0,
        "open_hold_q_rad": 0.40,
        "open_hold_max_s": 0.85,
        "open_hold_goal_r_m": 0.035,
        "open_hold_max_z_m": 0.016,
        "release_open_thresh": -0.15,
        "release_latch_enabled": True,
        "release_settle_s": 0.15,
        "estimator_resight_guard": True,
    }
    _, _, kin, policy, core, q_ready, ad = make_env_objects(
        rn_overrides=rn_es, action=[0.0, 0.0, 0.0, 0.0, 1.0],
    )
    dt = core.dt
    q_goal = _solve_pose(kin, q_ready, [0.39, 0.0, 0.012])
    q_goal[GRIPPER_INDEX] = 0.172
    c_goal = np.array([0.39, 0.0])

    t = 0.0
    for _ in range(3):
        _, _, _, info_g, _ = ad.step(t, q_goal, c_goal, 0.0)
        t += dt
    est_before = np.asarray(info_g["cube_est"][:2], dtype=float).copy()

    # Initiate release at goal
    policy.set_action([0.0, 0.0, 0.0, 0.0, -0.5])
    _, _, _, _, meta = ad.step(t, q_goal, None, None)
    assert meta["release_latched"] is True
    t += dt

    # Partial-jaw noisy detection while q_grip=0.22 < 0.40 must be suppressed
    q_opening = q_goal.copy()
    q_opening[GRIPPER_INDEX] = 0.22
    noisy_det = est_before + np.array([-0.010, 0.008])
    for _ in range(3):
        _, _, _, info_sup, meta_sup = ad.step(t, q_opening, noisy_det, 0.2)
        assert meta_sup["release_latched"] is True
        assert np.allclose(info_sup["cube_est"][:2], est_before, atol=1e-4)
        t += dt

    # Once jaw clears >= 0.40 and settle finishes, fresh detections update cube_est normally
    q_cleared = q_goal.copy()
    q_cleared[GRIPPER_INDEX] = 0.45
    for _ in range(5):
        _, _, _, info_after, meta_after = ad.step(t, q_cleared, noisy_det, 0.2)
        t += dt
    assert meta_after["release_latched"] is False
    assert np.linalg.norm(np.asarray(info_after["cube_est"][:2]) - noisy_det) < 1e-6


def test_JO1_grasp_jaw_contact_offset_rigid_rotation_and_recenter():
    rn_jo = {
        **BASELINE_SMOOTH_OFF,
        "freeze_vision_dist_m": 0.0,
        "close_hold_q_rad": None,
        "approach_guard_z_m": 0.0,
        "trim_ki": 0.0,
        "grasp_obs_remap_enabled": True,
        "grasp_obs_band": [0.10, 0.30],
        "grasp_obs_target": 0.02,
        "grasp_obs_stall_s": 0.15,
        "grasp_obs_recenter_enabled": True,
        "grasp_jaw_contact_offset_m": -0.0055,
    }
    _, _, kin, policy, core, q_ready, ad = make_env_objects(
        rn_overrides=rn_jo, action=[0.0, 0.0, 0.0, 0.0, 1.0],
    )
    seen = []
    policy.set_fn(lambda o: (seen.append(np.array(o, copy=True)), np.array([0.0, 0.0, 0.0, 0.0, 1.0]))[1])
    dt = core.dt

    # Pose at +90 deg wrist_roll holding cube with tangent offset +0.003 m
    q_hold = _solve_pose(kin, q_ready, [0.30, 0.0, 0.035])
    q_hold[ROLL_INDEX] = math.pi / 2.0
    q_hold[GRIPPER_INDEX] = 0.172
    _, rot0 = kin.site_pose(q_hold)
    z0 = rot0[:2, 2] / np.linalg.norm(rot0[:2, 2])
    t0 = np.array([-z0[1], z0[0]])
    gp0 = kin.fk(q_hold)["grasp_point"]
    c_init = gp0[:2] + 0.003 * t0

    # Visible step establishes core.grip_closed_cmd=True and initial tangent offset
    ad.step(0.0, q_hold, c_init, 0.0)
    # Blind carry steps until grasp_obs_remap + recenter activate
    for i in range(1, 8):
        _, _, _, info_b, meta_b = ad.step(i * dt, q_hold, None, None)
    assert meta_b["grasp_obs_remap"] is True and meta_b["grasp_obs_recenter"] is True
    expected_off0 = -0.0055 * z0 + 0.003 * t0
    assert np.allclose(core.estimator._grasp_offset, expected_off0, atol=1e-4)
    assert np.allclose(seen[-1][16:18], -0.0055 * z0, atol=1e-4)

    # Rotate wrist_roll by -30 deg during blind carry -> estimator._grasp_offset rotates rigidly
    q_rot = q_hold.copy()
    q_rot[ROLL_INDEX] -= 0.5
    _, rot1 = kin.site_pose(q_rot)
    z1 = rot1[:2, 2] / np.linalg.norm(rot1[:2, 2])
    t1 = np.array([-z1[1], z1[0]])
    ad.step(8 * dt, q_rot, None, None)
    expected_off1 = -0.0055 * z1 + 0.003 * t1
    assert np.allclose(core.estimator._grasp_offset, expected_off1, atol=1e-4)
    assert np.allclose(seen[-1][16:18], -0.0055 * z1, atol=1e-4)


# ---------------------------------------------------------------------- 팔 목표 변화량 제한 방식 (UR, 구 docs/24(→ docs/27 §6) Phase 5-3)
def _ur_tick(mode, max_delta):
    rn = {"target_smooth_alpha": 1.0, "max_arm_target_delta_rad": max_delta, "trim_ki": 0.0,
          "approach_guard_z_m": 0.0, "close_hold_q_rad": None, "arm_rate_limit_mode": mode}
    _, _, _, _, core, q_ready, ad = make_env_objects(rn_overrides=rn, action=[0.0, 0.0, 0.0, 0.0, -1.0])
    ad.reset()
    prev = q_ready[:5].copy()
    prev[0] -= 0.02      # shoulder_pan: 한계(0.04) 이내
    prev[1] -= 0.20      # shoulder_lift: 한계의 5배 → 이 관절만 넘침
    prev[ROLL_INDEX] -= 0.10
    ad._q_target_smooth_prev = prev.copy()
    _, q_tgt, _, _, _ = ad.step(0.0, q_ready, None, None)
    return ad, prev, q_tgt


def test_UR1_arm_rate_limit_auto_follows_run_config():
    _, _, _, _, core, q_ready, ad = make_env_objects()
    assert ad.arm_rate_limit_mode == "per_joint"           # A_sym_v8 run_config 에 키 없음 → per_joint
    core.cfg.setdefault("control", {})["joint_rate_limit"] = "uniform"
    ad2 = RealRunnerAdapter(core, ad.kin, q_ready, dict(ad.rn))
    assert ad2.arm_rate_limit_mode == "uniform"
    try:
        make_env_objects(rn_overrides={"arm_rate_limit_mode": "bogus"})
    except ValueError:
        pass
    else:
        raise AssertionError("invalid arm_rate_limit_mode must raise")


def test_UR2_uniform_preserves_arm_direction_when_one_joint_exceeds():
    _, prev, q_raw = _ur_tick("per_joint", 0.0)            # 제한 없음 → 원래 목표
    d_raw = q_raw[:5] - prev
    assert abs(d_raw[1]) > 0.04 and np.all(np.abs(d_raw[[0, 2, 3]]) < 0.04)
    ad_pj, _, q_pj = _ur_tick("per_joint", 0.04)
    ad_u, _, q_u = _ur_tick("uniform", 0.04)
    d_pj, d_u = q_pj[:5] - prev, q_u[:5] - prev
    assert np.allclose(d_pj, np.clip(d_raw, -0.04, 0.04), atol=1e-12)      # 기존 관절별 clip 그대로
    s = float(np.max(np.abs(d_raw[:4]) / 0.04))
    assert np.allclose(d_u[:4], d_raw[:4] / s, atol=1e-12)                  # 팔 4관절 같은 비율
    assert abs(abs(d_u[1]) - 0.04) < 1e-12
    cos = float(np.dot(d_u[:4], d_raw[:4]) / (np.linalg.norm(d_u[:4]) * np.linalg.norm(d_raw[:4])))
    assert cos > 1.0 - 1e-12                                                 # 방향 보존
    cos_pj = float(np.dot(d_pj[:4], d_raw[:4]) / (np.linalg.norm(d_pj[:4]) * np.linalg.norm(d_raw[:4])))
    assert cos_pj < cos
    assert abs(d_u[ROLL_INDEX] - d_pj[ROLL_INDEX]) < 1e-12                  # wrist_roll 은 개별 clip
    # 기대 이동(q_exp_prev)도 같은 방식: 측정(q_ready) 기준 step_lim_arm 으로 계산
    q_meas = ad_u._q_prev_meas
    exp_u = q_meas + rate_limited_delta(q_u[:5] - q_meas, ad_u.step_lim_arm, "uniform")
    exp_pj = q_meas + np.clip(q_pj[:5] - q_meas, -ad_pj.step_lim_arm, ad_pj.step_lim_arm)
    assert np.allclose(ad_u.q_exp_prev, exp_u, atol=1e-12)
    assert np.allclose(ad_pj.q_exp_prev, exp_pj, atol=1e-12)


# ---------------------------------------------------------------------- 보정 전부 off = PolicyCore (AO, W1b)
def test_AO1_adapter_all_off_equals_policy_core_including_release():
    """sim_faults.ADAPTER_ALL_OFF 이면 어댑터 목표·관측이 PolicyCore 와 같아야 한다 (접근·파지·목표 놓기·공중 놓기 포함).
    V7 놓기 키(open_hold/release_latch/resight_guard)가 '보정 off' 정의에서 빠져 러너 경로 성공률을 오진한 회귀 방지."""
    from tools.sim_faults import ADAPTER_ALL_OFF
    cfg, rn, kin, policy, core, q_ready, ad = make_env_objects(rn_overrides=dict(ADAPTER_ALL_OFF))
    ref_policy = FakePolicy()
    ref = PolicyCore(cfg, kin, ref_policy)
    ad.reset(); ref.reset()
    q_air = _solve_pose(kin, q_ready, [0.30, 0.0, 0.035])
    q_goal = _solve_pose(kin, q_ready, [0.39, 0.0, 0.012])
    script = []
    for k in range(6):   # 접근(열림)
        script.append((q_ready, np.array([0.30, 0.0]), [0.3, 0.0, -0.5, 0.2, -1.0]))
    for k in range(6):   # 공중 파지 → 공중 놓기
        q = q_air.copy(); q[GRIPPER_INDEX] = 0.172
        script.append((q, np.array([0.30, 0.0]), [0.0, 0.0, 0.0, 0.0, 1.0] if k < 4 else [0.0, 0.0, -1.0, 0.0, -1.0]))
    for k in range(10):  # 목표 위 파지 → 목표 놓기 (open_hold·latch 가 켜져 있으면 팔 목표가 고정됨)
        q = q_goal.copy(); q[GRIPPER_INDEX] = 0.172 if k < 6 else 0.20
        a = [0.0, 0.0, 0.0, 0.0, 1.0] if k < 5 else [1.0, 0.0, 1.0, 0.0, -0.5]
        script.append((q, np.array([0.39, 0.0]) if k % 3 else None, a))
    t = 0.0
    for q, cxy, a in script:
        policy.set_action(a); ref_policy.set_action(a)
        q_cmd, q_tgt, act, info, meta = ad.step(t, q, cxy, 0.0 if cxy is not None else None)
        q_ref, act_ref, info_ref = ref.step(q, cxy, 0.0 if cxy is not None else None)
        assert np.allclose(q_tgt, q_ref, atol=1e-12), (t, q_tgt - q_ref)
        assert np.allclose(q_cmd, q_tgt, atol=1e-12), (t, q_cmd - q_tgt)
        assert np.allclose(info["obs"], info_ref["obs"], atol=1e-7), t
        assert not meta["hold_open"] and not meta["release_latched"] and not meta["hold_close"]
        t += core.dt



def _release_gate_case():
    rn = {**BASELINE_SMOOTH_OFF, "trim_ki": 0.0, "approach_guard_z_m": 0.0,
          "close_hold_q_rad": None, "release_latch_enabled": True,
          "open_hold_q_rad": 0.40, "open_hold_max_s": 0.85, "release_settle_s": 0.15,
          "freeze_vision_dist_m": 0.045, "freeze_vision_max_z_m": 0.075}
    _, _, kin, policy, core, ready, ad = make_env_objects(rn_overrides=rn)
    q = _solve_pose(kin, ready, [0.39, 0.0, 0.012])
    q[GRIPPER_INDEX] = 0.172
    xy = np.array([0.39, 0.0])
    policy.set_action([0, 0, 0, 0, 1])
    for i in range(5):
        ad.step(i * core.dt, q, xy, 0.0)
    policy.set_action([0, 0, 0, 0, -0.5])
    _, _, _, _, meta = ad.step(0.25, q, None, None)
    assert meta["release_latched"]
    policy.set_action([0, 0, 0, 0, 0.8])
    return policy, core, ad, q, xy


def test_RG1_no_blind_reclose_or_false_regrasp_after_open_feedback():
    _, core, ad, q, xy = _release_gate_case()
    q[GRIPPER_INDEX] = 0.45
    for i in range(60):
        _, target, action, info, meta = ad.step(0.30 + i * core.dt, q, None, None)
        assert action[4] == -1 and not core.grip_closed_cmd
        assert not info["grasped_est"]
        assert target[GRIPPER_INDEX] == core.mapper.g_open
        assert meta["release_latched"] and meta["policy_a_grip"] == 0.8
    assert meta["release_state"] == "awaiting_vision"
    # Fresh upstream input permits retry even if approach freezing masks it
    # from the estimator. This must not become a permanent no-retry latch.
    _, _, action, _, meta = ad.step(3.35, q, xy, 0.0)
    assert meta["vision_frozen"]
    assert not meta["release_latched"] and action[4] > 0
    assert core.grip_closed_cmd


def test_RG2_timeout_is_not_open_confirmation_even_with_visible_cube():
    _, core, ad, q, xy = _release_gate_case()
    q[GRIPPER_INDEX] = 0.25
    for i in range(50):
        _, _, action, _, meta = ad.step(0.30 + i * core.dt, q, xy, 0.0)
        assert meta["release_latched"] and action[4] < 0
        assert not meta["release_open_confirmed"]
    assert meta["release_state"] == "open_timeout" and ad.release_done_t is None
    # The settling interval starts from measured opening, not elapsed timeout.
    q[GRIPPER_INDEX] = 0.45
    _, _, _, _, meta = ad.step(2.85, q, xy, 0.0)
    assert meta["release_state"] == "settling"
    _, _, _, _, meta = ad.step(2.95, q, xy, 0.0)
    assert meta["release_latched"]
    _, _, action, _, meta = ad.step(3.0, q, xy, 0.0)
    assert not meta["release_latched"] and action[4] > 0
    ad.reset()
    assert ad.release_done_t is None and not ad.release_latched


def test_RG3_release_diagnostics_append_preserves_legacy_csv_prefix():
    assert CSV_HEADER[37:41] == ["recovery_reason", "grasp_obs_remap", "grasp_hold_clamp", "grasp_obs_recenter"]
    assert CSV_HEADER[41:] == ["policy_a_grip", "release_latched", "hold_open", "release_state", "release_open_confirmed"]


def test_CP1_carry_parallax_deprojection_when_grasped_and_lifted():
    """CP1: carry_parallax_correction 활성 시 파지·상승 중에만 2D 높이 시차를 역보정한다."""
    from real.vision import reproject_parallax
    calib = {"camera_height_m": 0.48, "camera_nadir_xy": [0.327313, 0.040826]}

    # 기본값은 비활성(하위호환)
    _, _, _, _, _, q_ready, ad_off = make_env_objects(rn_overrides={
        **BASELINE_SMOOTH_OFF, "trim_ki": 0.0, "approach_guard_z_m": 0.0, "close_hold_q_rad": None,
    })
    assert ad_off.carry_parallax_enabled is False and ad_off.carry_max_z == 0.0

    rn_cp = {
        **BASELINE_SMOOTH_OFF,
        "freeze_vision_dist_m": 0.0,
        "close_hold_q_rad": None,
        "approach_guard_z_m": 0.0,
        "trim_ki": 0.0,
        "carry_parallax_correction": True,
        "carry_parallax_calib": calib,
        "carry_parallax_min_z_m": 0.015,
        "carry_parallax_ref_height_m": 0.025,
    }
    cfg, _, kin, policy, core, q_ready, ad = make_env_objects(rn_overrides=rn_cp, action=[0.0, 0.0, 0.0, 0.0, 1.0])
    q_high = _solve_pose(kin, q_ready, [0.385, 0.015, 0.110])
    q_high[GRIPPER_INDEX] = 0.162
    gp_high = kin.fk(q_high)["grasp_point"]
    true_xy = np.array([0.385, 0.015], dtype=float)
    h_true = float(gp_high[2]) - float(cfg["task"]["surface_z_m"]) + float(cfg["task"]["cube_half_size_m"])
    raw_cxy = reproject_parallax(true_xy, calib["camera_nadir_xy"], 0.48, h_true, 0.025)

    # 1) 비파지 상태에서는 시차 보정 안 함
    policy.set_action([0.0, 0.0, 0.0, 0.0, -1.0])
    q_open = q_high.copy()
    q_open[GRIPPER_INDEX] = 0.55
    _, _, _, info_open, _ = ad.step(0.0, q_open, raw_cxy, 0.0)
    assert np.allclose(info_open["cube_est"][:2], raw_cxy, atol=1e-6)

    # 2) 파지 + 상승 시에는 true_xy 로 정확히 역보정되어 추정됨
    policy.set_action([0.0, 0.0, 0.0, 0.0, 1.0])
    ad.step(0.05, q_high, raw_cxy, 0.0)  # grip_closed_cmd=True 진입
    _, _, _, info_grasp, _ = ad.step(0.10, q_high, raw_cxy, 0.0)
    assert np.linalg.norm(np.asarray(info_grasp["cube_est"][:2]) - true_xy) < 1e-4

    # 3) 테이블 고도(gp_z <= 0.015 m)에서는 보정 안 함
    ad.reset()
    q_low = _solve_pose(kin, q_ready, [0.30, 0.0, 0.010])
    q_low[GRIPPER_INDEX] = 0.162
    policy.set_action([0.0, 0.0, 0.0, 0.0, 1.0])
    ad.step(0.0, q_low, np.array([0.30, 0.0]), 0.0)
    _, _, _, info_low, _ = ad.step(0.05, q_low, np.array([0.30, 0.0]), 0.0)
    assert np.allclose(info_low["cube_est"][:2], [0.30, 0.0], atol=1e-4)


def test_CZ1_carry_max_z_clamps_target_and_blocks_upward_trim():
    """CZ1: carry_max_z_m 초과 시 파지 목표 고도를 상한으로 제한하고 상승 ref_model trim 누적을 막는다."""
    rn_cz = {
        **BASELINE_SMOOTH_OFF,
        "freeze_vision_dist_m": 0.0,
        "close_hold_q_rad": None,
        "approach_guard_z_m": 0.0,
        "trim_mode": "ref_model",
        "trim_ki": 3.5,
        "ref_trim_engage_rad": 0.010,
        "ref_trim_hold_rad": 0.002,
        "ref_trim_slew_rad": 0.004,
        "carry_max_z_m": 0.058,
    }
    _, _, kin, policy, core, q_ready, ad = make_env_objects(rn_overrides=rn_cz, action=[0.0, 0.0, 1.0, 0.0, 1.0])
    # 상승 액션(+z)으로 이미 carry_max_z(0.058) 부근에 있는 파지 상태 모사
    q_carry = _solve_pose(kin, q_ready, [0.36, 0.0, 0.060])
    q_carry[GRIPPER_INDEX] = 0.162
    cxy = np.array([0.36, 0.0])

    # 1틱째 grip_closed_cmd=True 진입, 2틱째부터 was_grasped_now=True + 상승 명령
    for i in range(15):
        q_cmd, q_tgt, _, _, meta = ad.step(i * core.dt, q_carry, cxy, 0.0)
    assert meta["carry_z_clamped"] is True
    assert float(kin.fk(q_tgt)["grasp_point"][2]) <= 0.058 + 1e-3
    # 상승 방향으로 trim 이 무한정 누적되지 않았는지 확인 (gp_z(q_meas + q_trim) <= gp_z(q_meas) + 2mm)
    gp_meas_z = float(kin.fk(q_carry)["grasp_point"][2])
    q_trimmed = q_carry.copy()
    q_trimmed[:5] += meta["q_trim"][:5]
    assert float(kin.fk(q_trimmed)["grasp_point"][2]) <= gp_meas_z + 0.002


def test_GM1_grasp_min_z_clamps_pregrasp_only():
    """GM1: grasp_min_z_m 은 비파지·열림 접근에서만 목표 Z 하한을 올리고 파지·놓기에서는 개입하지 않는다."""
    rn = {
        **BASELINE_SMOOTH_OFF,
        "freeze_vision_dist_m": 0.0,
        "close_hold_q_rad": None,
        "approach_guard_z_m": 0.0,
        "trim_ki": 0.0,
        "grasp_min_z_m": 0.009,
    }
    _, _, kin, policy, core, q_ready, ad = make_env_objects(rn_overrides=rn, action=[0.0, 0.0, -1.0, 0.0, -1.0])
    q_low = _solve_pose(kin, q_ready, [0.30, 0.0, 0.005])
    q_low[GRIPPER_INDEX] = 0.55
    _, q_tgt, _, _, meta = ad.step(0.0, q_low, np.array([0.30, 0.0]), 0.0)
    assert meta["grasp_min_z_clamped"] is True
    assert float(kin.fk(q_tgt)["grasp_point"][2]) >= 0.009 - 1e-3

    # 파지 닫힘(grip_closed_cmd=True) 상태에서는 grasp_min_z_m 미적용
    policy.set_action([0.0, 0.0, -1.0, 0.0, 1.0])
    q_hold = q_low.copy()
    q_hold[GRIPPER_INDEX] = 0.16
    ad.step(core.dt, q_hold, np.array([0.30, 0.0]), 0.0)
    _, _, _, _, meta_g = ad.step(2 * core.dt, q_hold, np.array([0.30, 0.0]), 0.0)
    assert meta_g["grasp_min_z_clamped"] is False


def test_MJ1_min_jerk_trajectory_and_build_ready_2seg():
    """MJ1: MinJerkTrajectory 시작/끝 속도 0·속도 제한 준수 및 2구간 큐브 회피 ready 궤적 검증."""
    cfg = yaml.safe_load((ROOT / "runs" / "A_front_p25_h1" / "run_config.yaml").read_text(encoding="utf-8"))
    rcfg = yaml.safe_load(REAL_CFG_PATH.read_text(encoding="utf-8"))
    rn = select_runner_cfg(rcfg["runner"], cfg)
    c = cfg["control"]
    kin = ArmKinematics(DEFAULT_MODEL, iterations=c["ik_iterations"], damping=c["ik_damping"],
                        orientation_weight=c["ik_orientation_weight"])
    core = PolicyCore(cfg, kin, FakePolicy())
    q_ready = runner_ready_pose(cfg, kin, rn)
    q_place, _, ok = core.mapper.solve(q_ready, np.array([0.39, 0.0, 0.014]))
    assert ok
    q_place[GRIPPER_INDEX] = 0.42

    traj = build_ready_trajectory(q_place, q_ready, kin, core.mapper, t0=10.0, vel_rad_s=0.35)
    assert len(traj.waypoints) == 3  # 2 segments (clearance + ready)
    q0, d0 = traj.eval(10.0)
    q_end, d_end = traj.eval(10.0 + traj.total_duration + 0.1)
    assert np.allclose(q0, q_place) and d0 is False
    assert np.allclose(q_end, q_ready) and d_end is True
    # Seg1 종료 시 그리퍼 이미 열림 + 고도 상승
    assert abs(float(traj.waypoints[1][GRIPPER_INDEX]) - float(q_ready[GRIPPER_INDEX])) < 1e-6
    assert float(kin.fk(traj.waypoints[1])["grasp_point"][2]) >= 0.055

    # 20 Hz 전 구간 최대 틱 변화량 <= vel_lim * 0.05 + 1e-6
    dt = 0.05
    prev = q_place.copy()
    ts = np.arange(10.0 + dt, 10.0 + traj.total_duration + dt, dt)
    for t in ts:
        qk, _ = traj.eval(float(t))
        dq = np.abs(qk[:5] - prev[:5]) / dt
        assert np.all(dq <= traj.vel_lim[:5] + 1e-6), dq
        prev = qk.copy()
    # 시작/종료 속도 ≈ 0
    q_first, _ = traj.eval(10.0 + dt)
    assert np.max(np.abs(q_first[:5] - q_place[:5])) < 0.002


def test_PR1_post_release_slew_suppresses_open_hold_exit_jump():
    """PR1: open_hold 해제 직후 post_release_slew_rad 가 1틱 급변을 제한한다."""
    rn = {
        **BASELINE_SMOOTH_OFF,
        "trim_ki": 0.0,
        "approach_guard_z_m": 0.0,
        "close_hold_q_rad": None,
        "release_latch_enabled": True,
        "open_hold_q_rad": 0.40,
        "open_hold_max_s": 0.85,
        "release_settle_s": 0.15,
        "post_release_slew_rad": 0.0175,
        "post_release_slew_s": 0.50,
    }
    _, _, kin, policy, core, q_ready, ad = make_env_objects(rn_overrides=rn)
    q = _solve_pose(kin, q_ready, [0.39, 0.0, 0.014])
    q[GRIPPER_INDEX] = 0.172
    xy = np.array([0.39, 0.0])
    policy.set_action([0.0, 0.0, 0.0, 0.0, 1.0])
    for i in range(4):
        ad.step(i * core.dt, q, xy, 0.0)
    # open_hold 진입 (release_latched=True)
    policy.set_action([0.0, 0.0, 0.0, 0.0, -1.0])
    _, q_prev, _, _, m0 = ad.step(0.20, q, xy, 0.0)
    assert m0["hold_open"] is True
    # 조가 열리며 open_hold 해제 + 큰 자세 변화(+Z/-X) 명령해도 target jump <= 0.0175 + 1e-9
    q_open = q.copy()
    q_open[GRIPPER_INDEX] = 0.45
    policy.set_action([-1.0, 1.0, 1.0, 0.0, -1.0])
    _, q_tgt, _, _, m1 = ad.step(0.25, q_open, xy, 0.0)
    assert m1["hold_open"] is False
    assert float(np.max(np.abs(q_tgt[:5] - q_prev[:5]))) <= 0.0175 + 1e-9


def test_AR1_post_place_auto_ready_lifecycle_and_goal_gate():
    """AR1: 목표 내 완전 해제 시 2구간 S-curve 자동 복귀가 켜지고 목표 이탈 시 취소, 목표 밖에서는 미동작."""
    rn = {
        **BASELINE_SMOOTH_OFF,
        "trim_ki": 0.0,
        "approach_guard_z_m": 0.0,
        "close_hold_q_rad": None,
        "release_latch_enabled": True,
        "open_hold_q_rad": 0.40,
        "open_hold_max_s": 0.85,
        "release_settle_s": 0.10,
        "post_release_slew_rad": 0.0175,
        "post_place_auto_ready": True,
        "post_place_enter_margin_m": 0.0015,
        "post_place_hold_margin_m": 0.0010,
        "post_place_hold_s": 0.25,
        "ready_traj_vel_rad_s": 0.35,
    }
    _, _, kin, policy, core, q_ready, ad = make_env_objects(rn_overrides=rn)
    q = _solve_pose(kin, q_ready, [0.39, 0.0, 0.014])
    q[GRIPPER_INDEX] = 0.172
    xy_in = np.array([0.39, 0.0])

    # 1) 목표 밖(0.370, 0.0) 에서 놓기 완료돼도 AUTO_READY 미진입
    xy_out = np.array([0.370, 0.0])
    policy.set_action([0.0, 0.0, 0.0, 0.0, 1.0])
    for i in range(4):
        ad.step(i * core.dt, q, xy_out, 0.0)
    policy.set_action([0.0, 0.0, 0.0, 0.0, -1.0])
    ad.step(0.20, q, xy_out, 0.0)
    q_open = q.copy()
    q_open[GRIPPER_INDEX] = 0.45
    ad.step(0.25, q_open, xy_out, 0.0)
    ad.step(0.35, q_open, xy_out, 0.0)  # settling 완료 (latched -> False)
    _, _, _, _, m_out = ad.step(0.40, q_open, xy_out, 0.0)
    assert m_out["post_place_active"] is False

    # 2) 목표 정중앙(0.390, 0.0) 놓기 완료 시 AUTO_READY 진입 -> ready 도달 후 완료
    ad.reset()
    policy.set_action([0.0, 0.0, 0.0, 0.0, 1.0])
    for i in range(4):
        ad.step(i * core.dt, q, xy_in, 0.0)
    policy.set_action([0.0, 0.0, 0.0, 0.0, -1.0])
    ad.step(0.20, q, xy_in, 0.0)
    ad.step(0.25, q_open, xy_in, 0.0)
    ad.step(0.35, q_open, xy_in, 0.0)  # settling 완료
    q_cmd, _, _, _, m_ar = ad.step(0.40, q_open, xy_in, 0.0)
    assert m_ar["post_place_active"] is True and m_ar["release_state"] == "auto_ready"
    # 궤적 종료까지 진행 (목표 내 유지)
    t_cur = 0.40
    m_cur = m_ar
    for _ in range(300):
        t_cur += core.dt
        q_sim = q_cmd.copy()
        q_cmd, _, _, _, m_cur = ad.step(t_cur, q_sim, xy_in, 0.0)
        if m_cur["post_place_done"]:
            break
    assert m_cur["post_place_done"] is True
    assert np.max(np.abs(q_cmd[:5] - q_ready[:5])) < 1e-4

    # 3) AUTO_READY 진행 중 큐브가 2틱 연속 목표 밖으로 나가면 취소하고 POLICY 복귀
    ad.reset()
    policy.set_action([0.0, 0.0, 0.0, 0.0, 1.0])
    for i in range(4):
        ad.step(i * core.dt, q, xy_in, 0.0)
    policy.set_action([0.0, 0.0, 0.0, 0.0, -1.0])
    ad.step(0.20, q, xy_in, 0.0)
    ad.step(0.25, q_open, xy_in, 0.0)
    ad.step(0.35, q_open, xy_in, 0.0)
    _, _, _, _, m_start = ad.step(0.40, q_open, xy_in, 0.0)
    assert m_start["post_place_active"] is True
    ad.step(0.45, q_open, xy_out, 0.0)
    _, _, _, _, m_cancel = ad.step(0.50, q_open, xy_out, 0.0)
    assert m_cancel["post_place_active"] is False and m_cancel["release_state"] == "policy"


def test_RW1_ref_trim_rewind_slew_mult_unwinds_faster():
    """RW1: ref_trim_rewind_slew_mult > 1 은 반전 해소를 가속하고 정방향 누적은 ref_trim_slew_rad 로 제한한다."""
    rn = {
        **BASELINE_SMOOTH_OFF,
        "freeze_vision_dist_m": 0.0,
        "close_hold_q_rad": None,
        "approach_guard_z_m": 0.0,
        "trim_mode": "ref_model",
        "trim_ki": 3.5,
        "ref_trim_engage_rad": 0.010,
        "ref_trim_hold_rad": 0.002,
        "ref_trim_slew_rad": 0.004,
        "ref_trim_rewind_slew_mult": 3.0,
    }
    _, _, _, _, core, q_ready, ad = make_env_objects(rn_overrides=rn)
    ad.reset()
    ad._ref_q = q_ready[:5].copy()
    ad._ref_q[2] += 0.08
    q_meas = q_ready.copy()
    ad._q_prev_meas = q_meas[:5].copy()
    # 정방향 누적은 1틱당 <= 0.004 rad
    _, _, _, _, m_wind = ad.step(0.0, q_meas, np.array([0.30, 0.0]), 0.0)
    assert 0.0 < float(m_wind["q_trim"][2]) <= 0.004 + 1e-9
    # 이미 큰 양(+) 트림이 있을 때 반대방향(-0.08) 오차가 생기면 <= 0.012 rad/tick 으로 빠르게 해소
    ad.q_trim[2] = 0.080
    ad._ref_engaged[2] = True
    ad._ref_q[2] = q_ready[2] - 0.08
    _, _, _, _, m_rew = ad.step(core.dt, q_meas, np.array([0.30, 0.0]), 0.0)
    unwound = 0.080 - float(m_rew["q_trim"][2])
    assert 0.008 < unwound <= 0.012 + 1e-9


if __name__ == "__main__":
    import traceback
    failed = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            try:
                fn()
                print(f"PASS {name}")
            except Exception as exc:
                failed += 1
                print(f"FAIL {name}: {exc}")
                traceback.print_exc()
    sys.exit(1 if failed else 0)
