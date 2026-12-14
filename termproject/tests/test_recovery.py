"""RecoveryWrapper 단위 시험 (R1~R6 + ROS 비의존성 검증).

실행: python -m tests.test_recovery
"""
from __future__ import annotations

import ast
import sys
from pathlib import Path

import numpy as np
import yaml

from pickplace.controller import PolicyCore
from pickplace.env import DEFAULT_MODEL
from pickplace.kinematics import GRIPPER_INDEX, JOINT_NAMES, ROLL_INDEX, ArmKinematics
from real.policy_runner import RealRunnerAdapter, runner_ready_pose
from real.recovery import RECOVERY_STATES, RecoveryWrapper

ROOT = Path(__file__).resolve().parents[1]
RUN_CFG_PATH = ROOT / "runs" / "A_sym_v8" / "run_config.yaml"
REAL_CFG_PATH = ROOT / "real" / "config" / "real.yaml"
RECOVERY_SRC = ROOT / "real" / "recovery.py"

REQUIRED_META_KEYS = {
    "vision_frozen",
    "hold_close",
    "q_trim",
    "recovery_state",
    "recovery_count",
    "recovery_trigger",
}
REQUIRED_INFO_KEYS = {"cube_est", "grasped_est", "ik_error", "grasp_point"}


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


class CountingAdapter(RealRunnerAdapter):
    """reset() 호출 횟수를 기록하는 RealRunnerAdapter 서브클래스."""

    def __init__(self, core: PolicyCore, kin: ArmKinematics, q_ready: np.ndarray, rn_cfg: dict) -> None:
        self.reset_calls = 0
        super().__init__(core, kin, q_ready, rn_cfg)

    def reset(self) -> None:
        self.reset_calls += 1
        super().reset()


def make_recovery_env(rn_overrides: dict | None = None, action=(0.0, 0.0, 0.0, 0.0, -1.0)):
    cfg = yaml.safe_load(RUN_CFG_PATH.read_text(encoding="utf-8"))
    rcfg = yaml.safe_load(REAL_CFG_PATH.read_text(encoding="utf-8"))
    rn_cfg = dict(rcfg["runner"])
    rn_cfg.update(
        {
            "recovery_enabled": True,
            "empty_close_detect_s": 0.3,
            "stall_detect_s": 2.5,
            "retreat_lift_z_m": 0.08,
            "wait_visible_frames": 5,
            "max_retries": 3,
            "open_timeout_s": 1.5,
            "lift_timeout_s": 1.5,
            "ready_timeout_s": 2.5,
            "release_hold_guard_s": 2.5,
        }
    )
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
    q_ready = runner_ready_pose(cfg, kin, rn_cfg)
    adapter = CountingAdapter(core, kin, q_ready, rn_cfg)
    wrapper = RecoveryWrapper(adapter, rn_cfg)
    return cfg, rn_cfg, kin, policy, core, q_ready, adapter, wrapper


def _make_low_pose(kin: ArmKinematics, q_seed: np.ndarray, xyz=(0.31, 0.0, 0.02), grip=-0.09) -> np.ndarray:
    q_low, err = kin.solve(q_seed, xyz)
    assert err < 0.01, f"low pose IK failed: {err}"
    q_low[GRIPPER_INDEX] = grip
    return q_low


def _assert_contract(info: dict, meta: dict) -> None:
    assert REQUIRED_INFO_KEYS.issubset(info.keys()), f"missing info keys: {REQUIRED_INFO_KEYS - set(info.keys())}"
    assert REQUIRED_META_KEYS.issubset(meta.keys()), f"missing meta keys: {REQUIRED_META_KEYS - set(meta.keys())}"
    assert meta["recovery_state"] in RECOVERY_STATES
    assert len(info["cube_est"]) == 3
    assert len(info["grasp_point"]) == 3
    assert len(meta["q_trim"]) >= 5


def _run_one_empty_close_recovery(wrapper: RecoveryWrapper, kin: ArmKinematics, policy: FakePolicy,
                                  q_ready: np.ndarray, t0: float, dt: float) -> tuple[float, dict]:
    """empty_close 1회 트리거부터 WAIT_DETECT -> POLICY 복귀까지 진행."""
    policy.set_action([0.0, 0.0, -1.0, 0.0, 1.0])
    q_low = _make_low_pose(kin, q_ready, xyz=(0.31, 0.0, 0.02), grip=-0.09)
    cxy = np.array([0.31, 0.0])
    t = t0

    # 6 ticks = 0.30 s -> triggers OPEN on 6th tick
    for i in range(6):
        _, _, _, info, meta = wrapper.step(t, q_low, cxy, 0.0)
        _assert_contract(info, meta)
        t += dt
    assert meta["recovery_state"] == "OPEN", f"expected OPEN, got {meta['recovery_state']}"

    # OPEN -> LIFT_Z08 via gripper opened >= 0.44
    q_opened = q_low.copy()
    q_opened[GRIPPER_INDEX] = 0.48
    _, _, _, info, meta = wrapper.step(t, q_opened, cxy, 0.0)
    _assert_contract(info, meta)
    assert meta["recovery_state"] == "LIFT_Z08"
    t += dt

    # LIFT_Z08 -> MOVE_READY via gp[2] >= 0.075
    q_lifted, err = kin.solve(q_opened, [0.31, 0.0, 0.082])
    assert err < 0.01
    q_lifted[GRIPPER_INDEX] = 0.55
    _, _, _, info, meta = wrapper.step(t, q_lifted, cxy, 0.0)
    _assert_contract(info, meta)
    assert meta["recovery_state"] == "MOVE_READY"
    t += dt

    # MOVE_READY -> WAIT_DETECT via q_ready
    _, _, _, info, meta = wrapper.step(t, q_ready, cxy, 0.0)
    _assert_contract(info, meta)
    assert meta["recovery_state"] == "WAIT_DETECT"
    t += dt

    # WAIT_DETECT -> POLICY after 5 visible frames
    for _ in range(5):
        _, _, _, info, meta = wrapper.step(t, q_ready, cxy, 0.0)
        _assert_contract(info, meta)
        t += dt
    assert meta["recovery_state"] == "POLICY"
    return t, meta


# ---------------------------------------------------------------------- R1
def test_R1_disabled_passthrough_and_meta_keys():
    _, rn_cfg, kin, policy_w, _, q_ready, _, wrapper = make_recovery_env({"recovery_enabled": False})
    _, _, _, policy_ref, _, _, ref_adapter, _ = make_recovery_env({"recovery_enabled": False})

    action = [1.0, 0.0, -1.0, 0.0, 1.0]
    policy_w.set_action(action)
    policy_ref.set_action(action)
    q_low = _make_low_pose(kin, q_ready, xyz=(0.31, 0.0, 0.02), grip=-0.09)
    cxy = np.array([0.31, 0.0])
    dt = wrapper.core.dt

    # Run 60 ticks (> 0.3 s empty_close and > 2.5 s arm_stall): must pass through untouched
    for i in range(60):
        t = i * dt
        q_cmd, q_tgt, act, info, meta = wrapper.step(t, q_low, cxy, 0.1)
        r_cmd, r_tgt, r_act, r_info, r_meta = ref_adapter.step(t, q_low, cxy, 0.1)
        _assert_contract(info, meta)
        assert np.allclose(q_cmd, r_cmd)
        assert np.allclose(q_tgt, r_tgt)
        assert np.allclose(act, r_act)
        assert np.allclose(info["obs"], r_info["obs"])
        assert meta["vision_frozen"] == r_meta["vision_frozen"]
        assert meta["hold_close"] == r_meta["hold_close"]
        assert np.allclose(meta["q_trim"], r_meta["q_trim"])
        assert meta["recovery_state"] == "POLICY"
        assert meta["recovery_count"] == 0
        assert meta["recovery_trigger"] is None


# ---------------------------------------------------------------------- R2
def test_R2_empty_close_full_state_machine_transition():
    _, _, kin, policy, core, q_ready, _, wrapper = make_recovery_env()
    dt = core.dt
    cxy = np.array([0.31, 0.0])
    policy.set_action([0.0, 0.0, -1.0, 0.0, 1.0])
    q_low = _make_low_pose(kin, q_ready, xyz=(0.31, 0.0, 0.02), grip=-0.09)
    gp_low = kin.fk(q_low)["grasp_point"]

    # Non-consecutive interruption: 4 closed-empty ticks then 1 open tick resets streak
    t = 0.0
    for _ in range(4):
        _, _, _, _, meta = wrapper.step(t, q_low, cxy, 0.0)
        assert meta["recovery_state"] == "POLICY"
        t += dt
    q_brief_open = q_low.copy()
    q_brief_open[GRIPPER_INDEX] = 0.20
    _, _, _, _, meta = wrapper.step(t, q_brief_open, cxy, 0.0)
    assert meta["recovery_state"] == "POLICY"
    t += dt

    # Now 5 consecutive closed-empty ticks (0.25 s < 0.3 s): still POLICY
    for _ in range(5):
        _, _, _, _, meta = wrapper.step(t, q_low, cxy, 0.0)
        assert meta["recovery_state"] == "POLICY"
        t += dt

    # 6th consecutive tick (0.30 s): triggers OPEN
    q_cmd, q_tgt, act, info, meta = wrapper.step(t, q_low, cxy, 0.0)
    _assert_contract(info, meta)
    assert meta["recovery_state"] == "OPEN"
    assert meta["recovery_count"] == 1
    assert meta["recovery_trigger"] == "empty_close"
    assert np.allclose(act, [0.0, 0.0, 0.0, 0.0, -1.0])
    assert np.allclose(q_tgt[:5], q_low[:5])
    assert abs(q_tgt[GRIPPER_INDEX] - core.mapper.g_open) < 1e-9
    assert np.allclose(q_cmd, q_tgt)
    t += dt

    # Stay in OPEN while gripper < 0.44
    q_opening = q_low.copy()
    q_opening[GRIPPER_INDEX] = 0.30
    q_cmd, q_tgt, act, info, meta = wrapper.step(t, q_opening, cxy, 0.0)
    assert meta["recovery_state"] == "OPEN"
    assert np.allclose(q_tgt[:5], q_low[:5])
    t += dt

    # Open >= 0.44 -> transition to LIFT_Z08 targeting (gp[0], gp[1], 0.08)
    q_opened = q_low.copy()
    q_opened[GRIPPER_INDEX] = 0.44
    q_cmd, q_tgt, act, info, meta = wrapper.step(t, q_opened, cxy, 0.0)
    _assert_contract(info, meta)
    assert meta["recovery_state"] == "LIFT_Z08"
    assert meta["recovery_trigger"] == "empty_close"
    gp_tgt = kin.fk(q_tgt)["grasp_point"]
    assert abs(gp_tgt[0] - gp_low[0]) < 0.015
    assert abs(gp_tgt[1] - gp_low[1]) < 0.015
    assert abs(gp_tgt[2] - 0.08) < 0.012
    assert abs(q_tgt[GRIPPER_INDEX] - core.mapper.g_open) < 1e-9
    t += dt

    # Stay in LIFT_Z08 while gp[2] < 0.075
    _, _, _, _, meta = wrapper.step(t, q_opened, cxy, 0.0)
    assert meta["recovery_state"] == "LIFT_Z08"
    t += dt

    # Reach z >= 0.075 -> transition to MOVE_READY
    q_lifted, err = kin.solve(q_opened, [gp_low[0], gp_low[1], 0.078])
    assert err < 0.01
    q_lifted[GRIPPER_INDEX] = core.mapper.g_open
    q_cmd, q_tgt, act, info, meta = wrapper.step(t, q_lifted, cxy, 0.0)
    _assert_contract(info, meta)
    assert meta["recovery_state"] == "MOVE_READY"
    assert np.allclose(q_tgt, q_ready)
    t += dt

    # Stay in MOVE_READY while far from q_ready
    q_far = q_lifted.copy()
    q_far[0] += 0.25
    _, _, _, _, meta = wrapper.step(t, q_far, cxy, 0.0)
    assert meta["recovery_state"] == "MOVE_READY"
    t += dt

    # Reach q_ready -> transition to WAIT_DETECT
    q_near = q_ready.copy()
    q_near[0] += 0.04
    q_near[GRIPPER_INDEX] = core.mapper.g_open - 0.10
    q_cmd, q_tgt, act, info, meta = wrapper.step(t, q_near, cxy, 0.0)
    _assert_contract(info, meta)
    assert meta["recovery_state"] == "WAIT_DETECT"
    assert np.allclose(q_cmd, q_ready)
    t += dt

    # WAIT_DETECT: 3 visible, 1 missing (resets streak), 4 visible -> still WAIT_DETECT
    for _ in range(3):
        _, _, _, _, meta = wrapper.step(t, q_ready, cxy, 0.0)
        assert meta["recovery_state"] == "WAIT_DETECT"
        t += dt
    _, _, _, _, meta = wrapper.step(t, q_ready, None, None)
    assert meta["recovery_state"] == "WAIT_DETECT"
    t += dt
    for _ in range(4):
        _, _, _, _, meta = wrapper.step(t, q_ready, cxy, 0.0)
        assert meta["recovery_state"] == "WAIT_DETECT"
        t += dt

    # 5th consecutive visible frame -> back to POLICY
    _, _, _, info, meta = wrapper.step(t, q_ready, cxy, 0.0)
    _assert_contract(info, meta)
    assert meta["recovery_state"] == "POLICY"
    assert meta["recovery_trigger"] is None
    assert meta["recovery_count"] == 1

    # Also verify timeout transitions and unreachable IK fallback to q_ready
    _, _, kin2, policy2, core2, q_ready2, _, w2 = make_recovery_env(
        {"retreat_lift_z_m": 5.0, "open_timeout_s": 0.2, "lift_timeout_s": 0.2, "ready_timeout_s": 0.2}
    )
    policy2.set_action([0.0, 0.0, -1.0, 0.0, 1.0])
    q_low2 = _make_low_pose(kin2, q_ready2, xyz=(0.31, 0.0, 0.02), grip=-0.09)
    t2 = 0.0
    for _ in range(6):
        _, _, _, _, m2 = w2.step(t2, q_low2, cxy, 0.0)
        t2 += core2.dt
    assert m2["recovery_state"] == "OPEN"
    # Timeout OPEN -> LIFT_Z08 (with unreachable z=5.0 -> fallback to q_ready)
    t2 += 0.25
    _, q_tgt2, _, _, m2 = w2.step(t2, q_low2, cxy, 0.0)
    assert m2["recovery_state"] == "LIFT_Z08"
    assert np.allclose(q_tgt2, q_ready2)
    # Timeout LIFT_Z08 -> MOVE_READY
    t2 += 0.25
    _, _, _, _, m2 = w2.step(t2, q_low2, cxy, 0.0)
    assert m2["recovery_state"] == "MOVE_READY"
    # Timeout MOVE_READY -> WAIT_DETECT
    t2 += 0.25
    _, _, _, _, m2 = w2.step(t2, q_low2, cxy, 0.0)
    assert m2["recovery_state"] == "WAIT_DETECT"


# ---------------------------------------------------------------------- R3
def test_R3_wait_detect_resets_adapter_and_preserves_core_steps():
    _, _, kin, policy, core, q_ready, adapter, wrapper = make_recovery_env()
    dt = core.dt
    cxy = np.array([0.31, 0.0])

    # Run 4 normal POLICY steps first
    policy.set_action([0.0, 0.0, 0.0, 0.0, -1.0])
    t = 0.0
    total_calls = 0
    for _ in range(4):
        wrapper.step(t, q_ready, cxy, 0.0)
        t += dt
        total_calls += 1
    assert core.steps == 4
    assert core.estimator.xy is not None

    # Trigger empty_close (6 steps) -> total_calls == 10
    policy.set_action([0.0, 0.0, -1.0, 0.0, 1.0])
    q_low = _make_low_pose(kin, q_ready, xyz=(0.31, 0.0, 0.02), grip=-0.09)
    for _ in range(6):
        wrapper.step(t, q_low, cxy, 0.0)
        t += dt
        total_calls += 1
    assert wrapper.state == "OPEN"
    assert core.steps == 10

    reset_before = adapter.reset_calls
    # OPEN -> LIFT_Z08 -> MOVE_READY -> WAIT_DETECT -> POLICY (8 recovery ticks)
    q_opened = q_low.copy()
    q_opened[GRIPPER_INDEX] = 0.50
    wrapper.step(t, q_opened, cxy, 0.0)
    t += dt
    total_calls += 1

    q_lifted, _ = kin.solve(q_opened, [0.31, 0.0, 0.082])
    q_lifted[GRIPPER_INDEX] = 0.55
    wrapper.step(t, q_lifted, cxy, 0.0)
    t += dt
    total_calls += 1

    wrapper.step(t, q_ready, cxy, 0.0)
    t += dt
    total_calls += 1
    assert wrapper.state == "WAIT_DETECT"

    for _ in range(5):
        _, _, _, _, meta = wrapper.step(t, q_ready, cxy, 0.0)
        t += dt
        total_calls += 1

    assert meta["recovery_state"] == "POLICY"
    assert adapter.reset_calls == reset_before + 1
    assert core.estimator.xy is None
    assert np.allclose(adapter.q_trim, 0.0)
    assert core.steps == total_calls, f"expected core.steps={total_calls}, got {core.steps}"

    # Verify next POLICY step computes time_fraction from preserved elapsed steps
    _, _, _, info, _ = wrapper.step(t, q_ready, cxy, 0.0)
    expected_tf = 1.0 - total_calls / core.max_steps
    assert abs(float(info["obs"][27]) - expected_tf) < 1e-6


# ---------------------------------------------------------------------- R4
def test_R4_arm_stall_and_suppression_gates():
    # 4a) Normal arm_stall trigger after 2.5 s (step 0 sets q_prev, steps 1..50 = 2.50 s)
    _, _, kin, policy, core, q_ready, _, wrapper = make_recovery_env()
    dt = core.dt
    cxy = np.array([0.30, 0.0])
    policy.set_action([1.0, 0.0, 0.0, 0.0, -1.0])

    t = 0.0
    for i in range(50):
        _, _, _, _, meta = wrapper.step(t, q_ready, cxy, 0.0)
        assert meta["recovery_state"] == "POLICY", f"premature stall trigger at step {i}"
        t += dt
    _, _, _, _, meta = wrapper.step(t, q_ready, cxy, 0.0)
    assert meta["recovery_state"] == "OPEN"
    assert meta["recovery_trigger"] == "arm_stall"
    assert meta["recovery_count"] == 1

    # 4b) Suppression 1: hold_close=True blocks stall accumulation
    _, _, _, policy_hc, core_hc, q_ready_hc, adapter_hc, _ = make_recovery_env()
    orig_step = adapter_hc.step

    def step_with_hold_close(ts, qm, cx, cy):
        qc, qt, act, inf, mt = orig_step(ts, qm, cx, cy)
        mt = dict(mt)
        mt["hold_close"] = True
        return qc, qt, act, inf, mt

    adapter_hc.step = step_with_hold_close
    w_hc = RecoveryWrapper(adapter_hc, {"recovery_enabled": True, "stall_detect_s": 2.5})
    policy_hc.set_action([1.0, 0.0, 0.0, 0.0, -1.0])
    for i in range(70):
        _, _, _, _, m_hc = w_hc.step(i * dt, q_ready_hc, cxy, 0.0)
        assert m_hc["recovery_state"] == "POLICY"
        assert m_hc["recovery_count"] == 0

    # 4c) Suppression 2: grasped_est=True blocks stall accumulation
    _, _, _, policy_gr, core_gr, q_ready_gr, _, w_gr = make_recovery_env({"close_hold_q_rad": None})
    policy_gr.set_action([1.0, 0.0, 0.0, 0.0, 1.0])
    q_grasped = q_ready_gr.copy()
    q_grasped[GRIPPER_INDEX] = 0.15  # > grasp_detect (-0.05) -> grasped_est=True after step 0
    for i in range(70):
        _, _, _, info_gr, m_gr = w_gr.step(i * dt, q_grasped, cxy, 0.0)
        if i >= 1:
            assert bool(info_gr["grasped_est"]) is True
        assert m_gr["recovery_state"] == "POLICY"
        assert m_gr["recovery_count"] == 0

    # 4d) Suppression 3: release_hold_guard blocks stall for 2.5 s when q_g > 0.35 after True->False
    _, _, _, policy_rl, core_rl, q_ready_rl, _, w_rl = make_recovery_env({"close_hold_q_rad": None})
    t = 0.0
    # Step 0..1: establish grasped_est=True
    policy_rl.set_action([1.0, 0.0, 0.0, 0.0, 1.0])
    for _ in range(2):
        _, _, _, info_rl, _ = w_rl.step(t, q_grasped, cxy, 0.0)
        t += dt
    assert bool(info_rl["grasped_est"]) is True

    # Step with open command so PolicyCore updates grip_closed_cmd=False and grasped_est transitions True->False
    policy_rl.set_action([1.0, 0.0, 0.0, 0.0, -1.0])
    q_released_open = q_ready_rl.copy()
    q_released_open[GRIPPER_INDEX] = 0.50
    _, _, _, info_rl, m_rl = w_rl.step(t, q_released_open, cxy, 0.0)
    assert bool(info_rl["grasped_est"]) is True  # previous tick's grip_closed_cmd
    t += dt

    # Now grasped_est transitions True -> False at t_release
    t_release = t
    while t <= t_release + 2.5 + 1e-9:
        _, _, _, info_rl, m_rl = w_rl.step(t, q_released_open, cxy, 0.0)
        assert bool(info_rl["grasped_est"]) is False
        assert m_rl["recovery_state"] == "POLICY", f"guard failed at t - t_release = {t - t_release:.3f}"
        t += dt

    # After guard expires (t > t_release + 2.5), stationary arm for 2.5 s SHOULD trigger arm_stall
    triggered = False
    for _ in range(55):
        _, _, _, _, m_rl = w_rl.step(t, q_released_open, cxy, 0.0)
        if m_rl["recovery_state"] == "OPEN":
            triggered = True
            assert m_rl["recovery_trigger"] == "arm_stall"
            break
        t += dt
    assert triggered, "arm_stall should trigger after release_hold_guard expires + stall_detect_s"

    # Also verify guard does NOT suppress when q_g <= 0.35 after release
    _, _, _, policy_lowg, _, q_ready_lowg, _, w_lowg = make_recovery_env({"close_hold_q_rad": None})
    t = 0.0
    policy_lowg.set_action([1.0, 0.0, 0.0, 0.0, 1.0])
    for _ in range(2):
        w_lowg.step(t, q_grasped, cxy, 0.0)
        t += dt
    policy_lowg.set_action([1.0, 0.0, 0.0, 0.0, -1.0])
    q_low_g = q_ready_lowg.copy()
    q_low_g[GRIPPER_INDEX] = 0.25  # <= 0.35 -> NOT stage-4 release pose
    triggered_lowg = False
    for _ in range(55):
        _, _, _, _, m_lg = w_lowg.step(t, q_low_g, cxy, 0.0)
        if m_lg["recovery_state"] == "OPEN":
            triggered_lowg = True
            break
        t += dt
    assert triggered_lowg, "stall should NOT be suppressed by release_hold_guard when q_g <= 0.35"


# ---------------------------------------------------------------------- R5
def test_R5_max_retries_blocks_further_triggers():
    _, _, kin, policy, core, q_ready, _, wrapper = make_recovery_env({"max_retries": 3})
    dt = core.dt
    t = 0.0

    for expected_cnt in (1, 2, 3):
        t, meta = _run_one_empty_close_recovery(wrapper, kin, policy, q_ready, t, dt)
        assert meta["recovery_count"] == expected_cnt

    # 4th empty_close attempt (> 0.3 s) must NOT enter recovery
    policy.set_action([0.0, 0.0, -1.0, 0.0, 1.0])
    q_low = _make_low_pose(kin, q_ready, xyz=(0.31, 0.0, 0.02), grip=-0.09)
    cxy = np.array([0.31, 0.0])
    for _ in range(20):
        _, _, _, _, meta = wrapper.step(t, q_low, cxy, 0.0)
        assert meta["recovery_state"] == "POLICY"
        assert meta["recovery_count"] == 3
        assert meta["recovery_trigger"] is None
        t += dt


# ---------------------------------------------------------------------- R6
def test_R6_reset_clears_all_state_and_counters():
    _, _, kin, policy, core, q_ready, adapter, wrapper = make_recovery_env()
    dt = core.dt
    t = 0.0

    # Complete 1 recovery and enter a 2nd OPEN state with active accumulators
    t, _ = _run_one_empty_close_recovery(wrapper, kin, policy, q_ready, t, dt)
    assert wrapper.recovery_count == 1

    policy.set_action([0.0, 0.0, -1.0, 0.0, 1.0])
    q_low = _make_low_pose(kin, q_ready, xyz=(0.31, 0.0, 0.02), grip=-0.09)
    cxy = np.array([0.31, 0.0])
    for _ in range(6):
        wrapper.step(t, q_low, cxy, 0.0)
        t += dt
    assert wrapper.state == "OPEN"
    assert wrapper.recovery_count == 2
    assert wrapper.trigger == "empty_close"

    reset_before = adapter.reset_calls
    wrapper.reset()

    assert adapter.reset_calls == reset_before + 1
    assert wrapper.state == "POLICY"
    assert wrapper.recovery_count == 0
    assert wrapper.trigger is None
    assert wrapper._empty_acc == 0.0
    assert wrapper._stall_acc == 0.0
    assert wrapper._vis_streak == 0
    assert wrapper._q_prev is None
    assert wrapper._prev_grasped is False
    assert wrapper._release_t is None
    assert core.steps == 0

    # Fresh cycle triggers cleanly from 0 -> 1
    _, meta = _run_one_empty_close_recovery(wrapper, kin, policy, q_ready, 0.0, dt)
    assert meta["recovery_count"] == 1
    assert meta["recovery_state"] == "POLICY"


# ---------------------------------------------------------------------- R7
def _enter_wait_detect(wrapper, kin, policy, q_ready, dt):
    """empty_close 트리거 후 WAIT_DETECT 진입까지 진행. (t_next, t_enter) 반환."""
    policy.set_action([0.0, 0.0, -1.0, 0.0, 1.0])
    q_low = _make_low_pose(kin, q_ready, xyz=(0.31, 0.0, 0.02), grip=-0.09)
    cxy = np.array([0.31, 0.0])
    t = 0.0
    for _ in range(6):
        wrapper.step(t, q_low, cxy, 0.0)
        t += dt
    q_opened = q_low.copy()
    q_opened[GRIPPER_INDEX] = 0.48
    wrapper.step(t, q_opened, cxy, 0.0)
    t += dt
    q_lifted, _ = kin.solve(q_opened, [0.31, 0.0, 0.082])
    q_lifted[GRIPPER_INDEX] = 0.55
    wrapper.step(t, q_lifted, cxy, 0.0)
    t += dt
    _, _, _, _, meta = wrapper.step(t, q_ready, cxy, 0.0)
    assert meta["recovery_state"] == "WAIT_DETECT"
    t_enter = t
    return t + dt, t_enter


def test_R7_wait_detect_timeout_holds_ready_and_recovers():
    _, _, kin, policy, core, q_ready, _, w = make_recovery_env({"wait_detect_timeout_s": 1.0})
    dt = core.dt
    t, t_enter = _enter_wait_detect(w, kin, policy, q_ready, dt)
    cxy = np.array([0.31, 0.0])
    assert w.recovery_count == 1
    # 타임아웃 전: reason 없음
    while t - t_enter < 1.0 - 1e-9:
        q_cmd, _, _, _, meta = w.step(t, q_ready, None, None)
        assert meta["recovery_state"] == "WAIT_DETECT"
        assert meta["recovery_reason"] is None
        assert meta["recovery_trigger"] == "empty_close"
        t += dt
    # 타임아웃 시점: ready 유지 + reason 표기, 상태 유지, 재시도 카운트 불변
    for _ in range(40):
        q_cmd, q_tgt, _, _, meta = w.step(t, q_ready, None, None)
        assert meta["recovery_state"] == "WAIT_DETECT"
        assert meta["recovery_reason"] == "wait_detect_timeout"
        assert meta["recovery_trigger"] == "wait_detect_timeout"
        assert meta["recovery_count"] == 1
        assert np.allclose(q_cmd, q_ready) and np.allclose(q_tgt, q_ready)
        t += dt
    # 검출 재개 -> POLICY 복귀
    for _ in range(5):
        _, _, _, _, meta = w.step(t, q_ready, cxy, 0.0)
        t += dt
    assert meta["recovery_state"] == "POLICY"
    assert meta["recovery_trigger"] is None
    assert meta["recovery_reason"] is None
    assert meta["recovery_count"] == 1


def test_R7_detection_before_timeout_is_unchanged():
    _, _, kin, policy, core, q_ready, _, w = make_recovery_env({"wait_detect_timeout_s": 1.0})
    dt = core.dt
    t, _ = _enter_wait_detect(w, kin, policy, q_ready, dt)
    cxy = np.array([0.31, 0.0])
    for _ in range(4):
        _, _, _, _, meta = w.step(t, q_ready, cxy, 0.0)
        assert meta["recovery_state"] == "WAIT_DETECT"
        assert meta["recovery_reason"] is None
        t += dt
    _, _, _, _, meta = w.step(t, q_ready, cxy, 0.0)
    assert meta["recovery_state"] == "POLICY"
    assert meta["recovery_trigger"] is None
    assert meta["recovery_reason"] is None
    assert meta["recovery_count"] == 1


def test_R7_timeout_disabled_keeps_old_behavior():
    for val in (0.0, -1.0):
        _, _, kin, policy, core, q_ready, _, w = make_recovery_env({"wait_detect_timeout_s": val})
        dt = core.dt
        t, _ = _enter_wait_detect(w, kin, policy, q_ready, dt)
        for _ in range(int(60.0 / dt)):
            _, _, _, _, meta = w.step(t, q_ready, None, None)
            assert meta["recovery_state"] == "WAIT_DETECT"
            assert meta["recovery_reason"] is None
            assert meta["recovery_trigger"] == "empty_close"
            t += dt


def test_R8_wait_detect_requires_distinct_detections():
    cxy = np.array([0.31, 0.0])
    # 같은 검출(seq=1)을 여러 틱 재사용 -> 완료되지 않음
    _, _, kin, policy, core, q_ready, _, w = make_recovery_env()
    t, _ = _enter_wait_detect(w, kin, policy, q_ready, core.dt)
    for _ in range(12):
        _, _, _, _, meta = w.step(t, q_ready, cxy, 0.0, cube_seq=1)
        assert meta["recovery_state"] == "WAIT_DETECT"
        t += core.dt
    # 서로 다른 검출 5개 -> 완료
    _, _, kin, policy, core, q_ready, _, w = make_recovery_env()
    t, _ = _enter_wait_detect(w, kin, policy, q_ready, core.dt)
    for i in range(5):
        _, _, _, _, meta = w.step(t, q_ready, cxy, 0.0, cube_seq=10 + i)
        assert meta["recovery_state"] == ("WAIT_DETECT" if i < 4 else "POLICY")
        t += core.dt
    # 신규 검출 사이의 캐시 틱은 증가/리셋 없음 (2틱씩 재사용해도 5개째에 완료)
    _, _, kin, policy, core, q_ready, _, w = make_recovery_env()
    t, _ = _enter_wait_detect(w, kin, policy, q_ready, core.dt)
    for i in range(5):
        for _ in range(2):
            _, _, _, _, meta = w.step(t, q_ready, cxy, 0.0, cube_seq=20 + i)
            t += core.dt
        assert meta["recovery_state"] == ("WAIT_DETECT" if i < 4 else "POLICY")


def test_R8_none_tick_resets_streak_with_seq():
    cxy = np.array([0.31, 0.0])
    _, _, kin, policy, core, q_ready, _, w = make_recovery_env()
    t, _ = _enter_wait_detect(w, kin, policy, q_ready, core.dt)
    for i in range(4):
        w.step(t, q_ready, cxy, 0.0, cube_seq=1 + i)
        t += core.dt
    w.step(t, q_ready, None, None, cube_seq=None)   # 리셋
    t += core.dt
    for i in range(4):
        _, _, _, _, meta = w.step(t, q_ready, cxy, 0.0, cube_seq=100 + i)
        assert meta["recovery_state"] == "WAIT_DETECT"
        t += core.dt
    _, _, _, _, meta = w.step(t, q_ready, cxy, 0.0, cube_seq=104)
    assert meta["recovery_state"] == "POLICY"


def test_R9_recovery_preserves_roll_offset():
    off = 1.5708
    _, _, kin, policy, core, q_ready, _, wrapper = make_recovery_env(
        {"grasp_roll_offset_rad": off, "target_smooth_alpha": 1.0, "max_arm_target_delta_rad": 0.0}
    )
    assert abs(float(q_ready[ROLL_INDEX]) - off) < 1e-4
    dt = core.dt
    cxy = np.array([0.31, 0.0])
    policy.set_action([0.0, 0.0, -1.0, 0.0, 1.0])

    # Perturb roll away from +1.5708 while in low pose to verify recovery restores roll ~ +1.5708
    q_low = _make_low_pose(kin, q_ready, xyz=(0.31, 0.0, 0.02), grip=-0.09)
    q_low[ROLL_INDEX] = off - 0.30
    t = 0.0
    for _ in range(6):
        _, _, _, _, meta = wrapper.step(t, q_low, cxy, 0.0)
        t += dt
    assert meta["recovery_state"] == "OPEN"

    # OPEN -> LIFT_Z08: target roll must be restored to q_ready[ROLL_INDEX] ~ +1.5708
    q_opened = q_low.copy()
    q_opened[GRIPPER_INDEX] = 0.48
    _, q_tgt_lift, _, _, meta = wrapper.step(t, q_opened, cxy, 0.0)
    assert meta["recovery_state"] == "LIFT_Z08"
    assert abs(float(q_tgt_lift[ROLL_INDEX]) - off) < 1e-3, q_tgt_lift[ROLL_INDEX]
    t += dt

    # LIFT_Z08 -> MOVE_READY: target roll stays ~ +1.5708
    q_lifted, err = kin.solve(q_opened, [0.31, 0.0, 0.082])
    assert err < 0.01
    q_lifted[GRIPPER_INDEX] = 0.55
    _, q_tgt_ready, _, _, meta = wrapper.step(t, q_lifted, cxy, 0.0)
    assert meta["recovery_state"] == "MOVE_READY"
    assert abs(float(q_tgt_ready[ROLL_INDEX]) - off) < 1e-3, q_tgt_ready[ROLL_INDEX]
    t += dt

    # MOVE_READY -> WAIT_DETECT: target roll stays ~ +1.5708
    q_cmd_wait, q_tgt_wait, _, _, meta = wrapper.step(t, q_ready, cxy, 0.0)
    assert meta["recovery_state"] == "WAIT_DETECT"
    assert abs(float(q_tgt_wait[ROLL_INDEX]) - off) < 1e-3
    assert abs(float(q_cmd_wait[ROLL_INDEX]) - off) < 1e-3


def test_R10_recovery_trim_respects_trim_max_by_joint():
    _, _, _, _, _, q_ready, adapter, wrapper = make_recovery_env(
        {
            "trim_ki": 4.5,
            "trim_max_rad": 0.10,
            "trim_max_by_joint": {"shoulder_lift": 0.14},
            "trim_deadzone_rad": 0.002,
        }
    )
    lift_idx = JOINT_NAMES.index("shoulder_lift")
    assert abs(float(adapter.trim_max_vec[lift_idx]) - 0.14) < 1e-12

    q_meas = q_ready.copy()
    q_tgt_pos = q_ready.copy()
    q_tgt_pos[:5] += 0.50
    for _ in range(40):
        q_cmd = wrapper._apply_recovery_trim(q_tgt_pos, q_meas)
    for idx in range(5):
        expected_cap = 0.14 if idx == lift_idx else 0.10
        assert abs(float(wrapper._rec_trim[idx]) - expected_cap) < 1e-12, (idx, wrapper._rec_trim[idx])
    assert np.allclose(q_cmd[:5], q_tgt_pos[:5] + wrapper._rec_trim, atol=1e-12)

    wrapper._rec_trim[:] = 0.0
    q_tgt_neg = q_ready.copy()
    q_tgt_neg[:5] -= 0.50
    for _ in range(40):
        q_cmd = wrapper._apply_recovery_trim(q_tgt_neg, q_meas)
    for idx in range(5):
        expected_cap = -0.14 if idx == lift_idx else -0.10
        assert abs(float(wrapper._rec_trim[idx]) - expected_cap) < 1e-12, (idx, wrapper._rec_trim[idx])


def test_R11_hold_open_suppresses_arm_stall():
    _, _, _, policy, core, q_ready, adapter, _ = make_recovery_env()
    dt = core.dt
    cxy = np.array([0.39, 0.0])
    orig_step = adapter.step

    def step_with_hold_open(ts, qm, cx, cy):
        qc, qt, act, inf, mt = orig_step(ts, qm, cx, cy)
        mt = dict(mt)
        mt["hold_open"] = True
        return qc, qt, act, inf, mt

    adapter.step = step_with_hold_open
    wrapper = RecoveryWrapper(adapter, {"recovery_enabled": True, "stall_detect_s": 2.5})
    policy.set_action([1.0, 0.0, 0.0, 0.0, -1.0])
    for i in range(70):
        _, _, _, _, meta = wrapper.step(i * dt, q_ready, cxy, 0.0)
        assert meta["recovery_state"] == "POLICY"
        assert meta["recovery_count"] == 0
        assert meta["hold_open"] is True


def test_R12_reset_time_fraction_on_retry():
    _, _, kin, policy, core, q_ready, _, wrapper = make_recovery_env({"recovery_reset_time_fraction": True})
    assert wrapper.reset_time_on_retry is True
    dt = core.dt
    cxy = np.array([0.31, 0.0])

    policy.set_action([0.0, 0.0, 0.0, 0.0, -1.0])
    t = 0.0
    for _ in range(4):
        wrapper.step(t, q_ready, cxy, 0.0)
        t += dt
    assert core.steps == 4

    t, meta = _run_one_empty_close_recovery(wrapper, kin, policy, q_ready, t, dt)
    assert meta["recovery_state"] == "POLICY"
    assert meta["recovery_count"] == 1
    assert core.steps == 0

    _, _, _, info, meta = wrapper.step(t, q_ready, cxy, 0.0)
    assert meta["recovery_state"] == "POLICY"
    assert meta["recovery_count"] == 1
    assert abs(float(info["obs"][27]) - 1.0) < 1e-6


def test_R13_recovery_trim_skipped_for_ref_model_mode():
    _, _, kin, policy, core, q_ready, adapter, wrapper = make_recovery_env(
        {
            "trim_mode": "ref_model",
            "trim_ki": 3.5,
            "trim_max_rad": 0.10,
            "trim_max_by_joint": {"shoulder_lift": 0.14},
            "trim_deadzone_rad": 0.002,
        }
    )
    assert adapter.trim_mode == "ref_model"
    assert abs(float(adapter.trim_ki) - 3.5) < 1e-12

    q_meas = q_ready.copy()
    q_tgt = q_ready.copy()
    q_tgt[:5] += 0.50
    for _ in range(40):
        q_cmd = wrapper._apply_recovery_trim(q_tgt, q_meas)
    assert np.allclose(wrapper._rec_trim, 0.0, atol=1e-12)
    assert np.allclose(q_cmd, q_tgt, atol=1e-12)

    adapter.trim_mode = "carry"
    for _ in range(10):
        q_cmd_carry = wrapper._apply_recovery_trim(q_tgt, q_meas)
    assert np.allclose(wrapper._rec_trim, 0.0, atol=1e-12)
    assert np.allclose(q_cmd_carry, q_tgt, atol=1e-12)

    adapter.trim_mode = "ref_model"
    policy.set_action([0.0, 0.0, 0.0, 0.0, -1.0])
    dt = core.dt
    _, meta = _run_one_empty_close_recovery(wrapper, kin, policy, q_ready, 0.0, dt)
    assert meta["recovery_state"] == "POLICY"
    assert meta["recovery_count"] == 1
    assert np.allclose(wrapper._rec_trim, 0.0, atol=1e-12)


# ---------------------------------------------------------------------- R14
def test_R14_post_place_active_suppresses_arm_stall():
    """post_place_active=True 구간(S-curve 시작/종료 저속)에서는 arm_stall 복구가 오작동하지 않아야 한다."""
    _, _, _, policy, core, q_ready, adapter, _ = make_recovery_env()
    orig_step = adapter.step

    def step_with_post_place(ts, qm, cx, cy):
        qc, qt, act, inf, mt = orig_step(ts, qm, cx, cy)
        mt = dict(mt)
        mt["post_place_active"] = True
        mt["release_state"] = "auto_ready"
        return qc + 0.1, qt + 0.1, act, inf, mt

    adapter.step = step_with_post_place
    wrapper = RecoveryWrapper(adapter, {"recovery_enabled": True, "stall_detect_s": 0.5})
    policy.set_action([0.0, 0.0, 0.0, 0.0, -1.0])
    cxy = np.array([0.39, 0.0])
    for i in range(40):
        _, _, _, _, meta = wrapper.step(i * core.dt, q_ready, cxy, 0.0)
        assert meta["recovery_state"] == "POLICY"
        assert meta["recovery_count"] == 0


# ---------------------------------------------------------------------- ROS independence check
def test_no_rclpy_import_in_recovery_module():
    src = RECOVERY_SRC.read_text(encoding="utf-8")
    tree = ast.parse(src)
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert "rclpy" not in imported, f"rclpy must not be imported in real/recovery.py, found {imported}"
    assert "rclpy" not in sys.modules


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
