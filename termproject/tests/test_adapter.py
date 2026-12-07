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
from pickplace.env import DEFAULT_MODEL
from pickplace.kinematics import GRIPPER_INDEX, JOINT_NAMES, ArmKinematics
from real.policy_runner import CSV_HEADER, RealRunnerAdapter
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
    assert math.isclose(meta["q_trim"][4], 0.14, rel_tol=0, abs_tol=1e-12), (
        f"expected +0.14 saturation, got {meta['q_trim'][4]}"
    )

    # Negative saturation via negative yaw command
    ad.reset()
    policy.set_action([0.0, 0.0, 0.0, -1.0, -1.0])
    for i in range(60):
        _, _, _, _, meta = ad.step(i * dt, q_ready, cxy, 0.0)
    assert math.isclose(meta["q_trim"][4], -0.14, rel_tol=0, abs_tol=1e-12), (
        f"expected -0.14 saturation, got {meta['q_trim'][4]}"
    )


def test_T3_trim_deadzone():
    cfg, _, _, policy, core, q_ready, ad = make_env_objects()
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
    cfg, _, _, policy, core, q_ready, ad = make_env_objects()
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
    _, _, kin, policy, core, q_ready, ad = make_env_objects()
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
        assert math.isclose(q_raw[GRIPPER_INDEX] - q_pol[GRIPPER_INDEX], 0.07, abs_tol=1e-12)
        q_back = ad.raw_to_policy_q(q_raw)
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
    assert math.isclose(q_raw_def[GRIPPER_INDEX], (q_meas[GRIPPER_INDEX] - 0.35) + 0.07, abs_tol=1e-12)

    # Explicit step_limit = 0.15 overrides max_jump
    q_raw_step = ad.policy_to_raw_q(q_pol, q_meas_pol=q_meas, step_limit=0.15)
    assert math.isclose(q_raw_step[0], q_meas[0] + 0.15, abs_tol=1e-12)
    assert math.isclose(q_raw_step[GRIPPER_INDEX], (q_meas[GRIPPER_INDEX] - 0.15) + 0.07, abs_tol=1e-12)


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
    assert rn_cfg["trim_ki"] == 3.0
    assert rn_cfg["freeze_vision_dist_m"] == 0.045
    assert rn_cfg["freeze_vision_max_z_m"] == 0.055
    assert rn_cfg["close_hold_q_rad"] == 0.16
    assert rn_cfg["floor_anti_windup_z_m"] == 0.012
    assert rn_cfg["require_cube_on_start"] is True
    assert rn_cfg["recovery_enabled"] is True
    assert len(CSV_HEADER) == 36

    cfg = yaml.safe_load(RUN_CFG_PATH.read_text(encoding="utf-8"))
    c = cfg["control"]
    kin = ArmKinematics(
        DEFAULT_MODEL,
        iterations=c["ik_iterations"],
        damping=c["ik_damping"],
        orientation_weight=c["ik_orientation_weight"],
    )
    policy = FakePolicy(action=[0.0, 0.0, 0.0, 0.0, 1.0])
    core = PolicyCore(cfg, kin, policy)
    q_ready = ready_pose(cfg, kin)
    adapter = RealRunnerAdapter(core, kin, q_ready, rn_cfg)
    wrapper = RecoveryWrapper(adapter, rn_cfg)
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


if __name__ == "__main__":
    failed = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            try:
                fn()
                print(f"PASS {name}")
            except Exception as exc:
                failed += 1
                print(f"FAIL {name}: {exc}")
    sys.exit(1 if failed else 0)
