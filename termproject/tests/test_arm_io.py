"""Offline unit tests for termproject_hw.hardware_interface and arm_io.

Run: python -m tests.test_arm_io
"""
from __future__ import annotations

import copy
import math
import py_compile
import sys
import tempfile
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
HW_PKG_ROOT = ROOT / "jetson_ws" / "src" / "termproject_hw"
JOINTS_YAML_PATH = HW_PKG_ROOT / "config" / "joints.yaml"
HARDWARE_IFACE_PATH = HW_PKG_ROOT / "termproject_hw" / "hardware_interface.py"
ARM_IO_PATH = HW_PKG_ROOT / "termproject_hw" / "arm_io.py"

if str(HW_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(HW_PKG_ROOT))

from termproject_hw.hardware_interface import (  # noqa: E402
    JointConfig,
    compute_ramp_step,
    load_joint_config,
    validate_target,
)


EXPECTED_JOINTS = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]


def _write_temp_yaml(data: dict, directory: str) -> str:
    path = Path(directory) / "joints.yaml"
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return str(path)


def test_load_actual_joints_yaml() -> None:
    cfg = load_joint_config(str(JOINTS_YAML_PATH))
    assert cfg.joint_names == EXPECTED_JOINTS, f"unexpected joints: {cfg.joint_names}"
    assert len(cfg.joint_names) == 6
    assert cfg.control_hz == 50.0, f"expected control_hz=50.0, got {cfg.control_hz}"
    assert cfg.publish_hz == 20.0
    assert cfg.heartbeat_hz == 10.0
    assert cfg.write_speed == 550, f"expected write_speed=550, got {cfg.write_speed}"
    assert cfg.write_acceleration == 12, (
        f"expected write_acceleration=12, got {cfg.write_acceleration}"
    )
    assert cfg.servo_type == "sts"


def test_yaml_defaults_and_clamping() -> None:
    base = yaml.safe_load(JOINTS_YAML_PATH.read_text(encoding="utf-8"))

    with tempfile.TemporaryDirectory() as tmpdir:
        # 1) Omitted write_speed / write_acceleration -> fallback defaults
        omitted = copy.deepcopy(base)
        omitted["feetech"].pop("write_speed", None)
        omitted["feetech"].pop("write_acceleration", None)
        cfg_default = load_joint_config(_write_temp_yaml(omitted, tmpdir))
        assert cfg_default.write_speed == 550
        assert cfg_default.write_acceleration == 12

        # 2) Lower-bound clamping
        low = copy.deepcopy(base)
        low["feetech"]["write_speed"] = 10
        low["feetech"]["write_acceleration"] = -5
        cfg_low = load_joint_config(_write_temp_yaml(low, tmpdir))
        assert cfg_low.write_speed == 50, f"got {cfg_low.write_speed}"
        assert cfg_low.write_acceleration == 0, f"got {cfg_low.write_acceleration}"

        # 3) Upper-bound clamping
        high = copy.deepcopy(base)
        high["feetech"]["write_speed"] = 5000
        high["feetech"]["write_acceleration"] = 300
        cfg_high = load_joint_config(_write_temp_yaml(high, tmpdir))
        assert cfg_high.write_speed == 4095, f"got {cfg_high.write_speed}"
        assert cfg_high.write_acceleration == 254, f"got {cfg_high.write_acceleration}"

        # 4) Exact boundary values preserved
        exact = copy.deepcopy(base)
        exact["feetech"]["write_speed"] = 50
        exact["feetech"]["write_acceleration"] = 254
        cfg_exact = load_joint_config(_write_temp_yaml(exact, tmpdir))
        assert cfg_exact.write_speed == 50
        assert cfg_exact.write_acceleration == 254

    # Direct dataclass construction backward compatibility
    direct = JointConfig(
        joint_names=cfg_default.joint_names,
        servo_id=cfg_default.servo_id,
        sign=cfg_default.sign,
        zero_offset_rad=cfg_default.zero_offset_rad,
        limit_rad=cfg_default.limit_rad,
        max_vel_rad_s=cfg_default.max_vel_rad_s,
        device=cfg_default.device,
        baudrate=cfg_default.baudrate,
        publish_hz=cfg_default.publish_hz,
        control_hz=cfg_default.control_hz,
        heartbeat_hz=cfg_default.heartbeat_hz,
        ticks_per_rev=cfg_default.ticks_per_rev,
        center_tick=cfg_default.center_tick,
        servo_type=cfg_default.servo_type,
    )
    assert direct.write_speed == 550
    assert direct.write_acceleration == 12


def test_validate_target() -> None:
    limits = {"shoulder_pan": (-1.5, 1.5)}
    tol = 0.02

    assert validate_target("shoulder_pan", 0.0, limits, tol) == ("ok", 0.0)
    assert validate_target("shoulder_pan", 1.5, limits, tol) == ("ok", 1.5)
    assert validate_target("shoulder_pan", -1.5, limits, tol) == ("ok", -1.5)

    status_hi, val_hi = validate_target("shoulder_pan", 1.515, limits, tol)
    assert status_hi == "clamped" and math.isclose(val_hi, 1.5)

    status_lo, val_lo = validate_target("shoulder_pan", -1.52, limits, tol)
    assert status_lo == "clamped" and math.isclose(val_lo, -1.5)

    assert validate_target("shoulder_pan", 1.521, limits, tol)[0] == "reject"
    assert validate_target("shoulder_pan", -1.521, limits, tol)[0] == "reject"
    assert validate_target("shoulder_pan", float("nan"), limits, tol)[0] == "reject"
    assert validate_target("shoulder_pan", float("inf"), limits, tol)[0] == "reject"
    assert validate_target("shoulder_pan", float("-inf"), limits, tol)[0] == "reject"


def test_compute_ramp_step_50hz_and_convergence() -> None:
    cfg = load_joint_config(str(JOINTS_YAML_PATH))
    dt = 1.0 / cfg.control_hz
    assert math.isclose(dt, 0.02, rel_tol=0.0, abs_tol=1e-12)

    # 1) Single-tick step size at 50 Hz: 0.35 / 50 = 0.007 rad for arm joints
    start = [0.0] * 6
    far_pos = [1.0] * 6
    next_pos, reached_pos = compute_ramp_step(start, far_pos, cfg)
    assert not reached_pos
    expected_steps = [cfg.max_vel_rad_s[name] / 50.0 for name in cfg.joint_names]
    assert math.isclose(expected_steps[0], 0.007, abs_tol=1e-12)
    for got, exp in zip(next_pos, expected_steps):
        assert math.isclose(got, exp, abs_tol=1e-12), f"got {got}, expected {exp}"

    # 2) Sign symmetry
    far_neg = [-1.0] * 6
    next_neg, reached_neg = compute_ramp_step(start, far_neg, cfg)
    assert not reached_neg
    for pos_val, neg_val in zip(next_pos, next_neg):
        assert math.isclose(pos_val, -neg_val, abs_tol=1e-12)

    # 3) Multi-step convergence to exact target
    # 0.035 rad on shoulder_pan (5 ticks at 0.007/tick), smaller on others
    target = [0.035, -0.021, 0.014, 0.018, -0.022, 0.024]
    cmd = list(start)
    steps_taken = 0
    reached = False
    for _ in range(20):
        cmd, reached = compute_ramp_step(cmd, target, cfg)
        steps_taken += 1
        if reached:
            break
    assert reached, "expected ramp to converge within 20 ticks"
    assert steps_taken == 5, f"expected 5 ticks for 0.035 rad at 0.007/tick, got {steps_taken}"
    for got, goal in zip(cmd, target):
        assert math.isclose(got, goal, abs_tol=1e-12)

    # 4) Already at target -> reached=True immediately
    cmd_same, reached_same = compute_ramp_step(target, target, cfg)
    assert reached_same
    for got, goal in zip(cmd_same, target):
        assert math.isclose(got, goal, abs_tol=1e-12)


def test_py_compile() -> None:
    py_compile.compile(str(HARDWARE_IFACE_PATH), doraise=True)
    py_compile.compile(str(ARM_IO_PATH), doraise=True)


def main() -> int:
    tests = [
        test_load_actual_joints_yaml,
        test_yaml_defaults_and_clamping,
        test_validate_target,
        test_compute_ramp_step_50hz_and_convergence,
        test_py_compile,
    ]
    for fn in tests:
        fn()
        print(f"[PASS] {fn.__name__}")
    print(f"All {len(tests)} tests passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
