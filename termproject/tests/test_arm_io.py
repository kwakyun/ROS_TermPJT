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
    DeadbandCompConfig,
    JointConfig,
    compute_deadband_comp,
    compute_ramp_step,
    deadband_comp_active,
    load_deadband_comp,
    load_joint_config,
    new_deadband_comp_state,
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


def test_compute_ramp_step_uniform_mode() -> None:
    cfg = load_joint_config(str(JOINTS_YAML_PATH))
    assert cfg.ramp_mode == "per_joint", "joints.yaml default must stay per_joint"
    assert cfg.ramp_uniform_joints == tuple(EXPECTED_JOINTS[:4])
    uni = copy.deepcopy(cfg)
    uni.ramp_mode = "uniform"
    start = [0.0] * 6
    # 1) shoulder_lift 만 한계 초과 → 팔 4관절이 같은 비율로 줄어 방향(비율) 보존, roll/gripper 는 개별 clip
    target = [0.002, 0.020, -0.004, 0.003, 0.5, -0.5]
    nxt_pj, _ = compute_ramp_step(start, target, cfg)
    nxt_u, reached = compute_ramp_step(start, target, uni)
    assert not reached
    s = 0.020 / (cfg.max_vel_rad_s["shoulder_lift"] / cfg.control_hz)
    for i in range(4):
        assert math.isclose(nxt_u[i], target[i] / s, abs_tol=1e-12), (i, nxt_u[i])
    assert math.isclose(nxt_u[1], 0.007, abs_tol=1e-12)
    # per_joint 는 lift 만 잘려 방향이 바뀐다(비율 깨짐)
    assert math.isclose(nxt_pj[0], 0.002, abs_tol=1e-12) and math.isclose(nxt_pj[1], 0.007, abs_tol=1e-12)
    for i in (4, 5):
        assert math.isclose(nxt_u[i], nxt_pj[i], abs_tol=1e-15), (i, nxt_u[i], nxt_pj[i])
    # 2) 모두 한계 이내면 per_joint 와 동일(한 틱에 도달)
    small = [0.001, -0.002, 0.003, -0.004, 0.005, 0.006]
    a, ra = compute_ramp_step(start, small, cfg)
    b, rb = compute_ramp_step(start, small, uni)
    assert ra and rb and a == b
    # 3) 수렴: 정확히 목표 도달
    cmd, reached = list(start), False
    for _ in range(200):
        cmd, reached = compute_ramp_step(cmd, target, uni)
        if reached:
            break
    assert reached and all(math.isclose(g, t, abs_tol=1e-12) for g, t in zip(cmd, target))
    # 4) yaml 키 로딩 및 잘못된 값 거부
    raw = yaml.safe_load(JOINTS_YAML_PATH.read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory() as tmp:
        raw["ramp_mode"] = "uniform"
        assert load_joint_config(_write_temp_yaml(raw, tmp)).ramp_mode == "uniform"
        raw["ramp_mode"] = "bogus"
        try:
            load_joint_config(_write_temp_yaml(raw, tmp))
        except ValueError:
            pass
        else:
            raise AssertionError("invalid ramp_mode must raise")


# ------------------------------------------------------------------ W6 서보 불감대 보상 (hardware_interface)
def _backlash_plant(w, L, db, lim):
    """시험용 서보: tools/sim_faults.ServoModel.apply 의 불감대 의미(|w - L| >= db 일 때만 lim 이하로 이동)."""
    out = list(L)
    for j in range(len(w)):
        d = w[j] - L[j]
        if abs(d) >= db[j]:
            out[j] = L[j] + max(-lim, min(lim, d))
    return out


def _closed_loop(comp, plant_db, targets, ticks_per_target=40, lim=0.007):
    """명령 시퀀스를 보상기 → 시험 서보로 돌려 (목표별 최종 오차, 쓰기 값, 상태) 반환. 측정은 5 틱에 2번(50/20 Hz) 갱신."""
    n = len(plant_db)
    L = [0.0] * n
    meas = list(L)
    st = new_deadband_comp_state(n, comp)
    errs, writes, k = [], [], 0
    for tgt in targets:
        for _ in range(ticks_per_target):
            fresh = (k % 5) in (0, 3)
            if fresh:
                meas = list(L)
            w, st = compute_deadband_comp(tgt, meas, st, comp, meas_fresh=fresh)
            writes.append(w)
            L = _backlash_plant(w, L, plant_db, lim)
            k += 1
        errs.append(max(abs(x - y) for x, y in zip(tgt, L)))
    return errs, writes, st


def test_deadband_comp_off_and_config() -> None:
    cfg = load_joint_config(str(JOINTS_YAML_PATH))
    comp = cfg.deadband_comp
    assert comp.mode == "off", "joints.yaml deadband_comp must default to off"
    assert len(comp.db_rad) == 6 and comp.db_rad[5] == 0.0, "gripper db must stay 0"
    st = new_deadband_comp_state(6, comp)
    cmd = [0.1, -0.2, 0.3, -0.4, 0.5, 0.6]
    out, st2 = compute_deadband_comp(cmd, [0.0] * 6, st, comp)
    assert out == cmd and st2 is st and not deadband_comp_active(st2)
    # 키 없음 = off, YAML 의 따옴표 없는 off(False) = off, 잘못된 mode / 관절 이름 / 음수 db 거부
    assert load_deadband_comp(None, EXPECTED_JOINTS).mode == "off"
    assert load_deadband_comp({"mode": False}, EXPECTED_JOINTS).mode == "off"
    for bad in ({"mode": "bogus"}, {"db_rad": {"nope": 0.1}}, {"mode": "stall", "db_rad": {"gripper": -1.0}}):
        try:
            load_deadband_comp(bad, EXPECTED_JOINTS)
        except ValueError:
            continue
        raise AssertionError(f"must raise: {bad}")
    raw = yaml.safe_load(JOINTS_YAML_PATH.read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory() as tmp:
        raw["deadband_comp"]["mode"] = "adaptive"
        c2 = load_joint_config(_write_temp_yaml(raw, tmp)).deadband_comp
        assert c2.mode == "adaptive" and math.isclose(c2.db_rad[2], 0.040)
        del raw["deadband_comp"]
        assert load_joint_config(_write_temp_yaml(raw, tmp)).deadband_comp.mode == "off"


def test_deadband_comp_inverse_dither_units() -> None:
    db = [0.03, 0.0]
    inv = DeadbandCompConfig(mode="inverse", db_rad=db, eps_rad=0.004, release_rad=0.002)
    st = new_deadband_comp_state(2)
    out, st = compute_deadband_comp([0.10, 0.10], [0.09, 0.0], st, inv)
    assert math.isclose(out[0], 0.13) and out[1] == 0.10, out   # db 0 관절은 통과
    assert deadband_comp_active(st)
    out, st = compute_deadband_comp([0.10, 0.10], [0.101, 0.0], st, inv)   # 지나침(부호 반전) → 해제
    assert math.isclose(out[0], 0.10) and st.engaged[0] == 0
    out, _ = compute_deadband_comp([0.10, 0.0], [0.0, 0.0], new_deadband_comp_state(2), inv,
                                   limits=[(-0.11, 0.11), (-1.0, 1.0)])
    assert math.isclose(out[0], 0.11)                               # 관절 한계로 자름
    dit = DeadbandCompConfig(mode="dither", db_rad=db, eps_rad=0.004)
    st = new_deadband_comp_state(2)
    seq = []
    for _ in range(4):
        out, st = compute_deadband_comp([0.10, 0.0], [0.09, 0.0], st, dit)
        seq.append(round(out[0], 6))
    assert seq == [0.13, 0.10, 0.13, 0.10], seq


def test_deadband_comp_closed_loop() -> None:
    """시험 서보(유격 0.03 rad)에서 stall/adaptive 는 정착 오차를 줄이고, 유격 0 서보에서는 명령을 바꾸지 않는다."""
    targets = [[0.01 * k] for k in range(1, 13)] + [[0.12 - 0.01 * k] for k in range(1, 7)]
    db_cfg = [0.03]
    off = DeadbandCompConfig(mode="off", db_rad=db_cfg)
    stall = DeadbandCompConfig(mode="stall", db_rad=db_cfg, eps_rad=0.004)
    adap = DeadbandCompConfig(mode="adaptive", db_rad=db_cfg, eps_rad=0.004, rev_eps_rad=0.002)
    e_off, _, _ = _closed_loop(off, [0.03], targets)
    e_stall, _, _ = _closed_loop(stall, [0.03], targets)
    e_adap, _, st_a = _closed_loop(adap, [0.03], targets)
    assert max(e_off[3:]) > 0.02, e_off          # 보상 없음: 정착 오차 ≈ 유격
    assert max(e_stall[3:]) < 0.012, e_stall     # 정지 확인 역보상
    assert max(e_adap[6:]) < 0.012, e_adap       # 학습 뒤
    assert 0.01 < st_a.db_hat[0] <= 0.03, st_a.db_hat
    # 유격 0 서보: 정지 표본·뒤처짐이 없으므로 보상이 걸리지 않아 쓰기 값 = 명령
    for comp in (stall, adap):
        _, writes, st = _closed_loop(comp, [0.0], targets)
        assert all(abs(w[0] - t[0]) < 1e-12 for w, t in zip(writes[39::40], targets)), comp.mode
        if comp.mode == "adaptive":
            assert st.db_hat[0] == 0.0, st.db_hat
    # stall 막힘 보호: 서보가 전혀 안 움직이면(유격 1 rad) max_blocked_samples 뒤 풀고 잠근다 → 명령 그대로
    _, writes, st = _closed_loop(stall, [1.0], [[0.01 * k] for k in range(1, 6)], ticks_per_target=60)
    assert st.engaged[0] == 0 and st.lock_cmd[0] is not None
    assert math.isclose(writes[-1][0], 0.05), writes[-1]


def test_py_compile() -> None:
    py_compile.compile(str(HARDWARE_IFACE_PATH), doraise=True)
    py_compile.compile(str(ARM_IO_PATH), doraise=True)


def main() -> int:
    tests = [
        test_load_actual_joints_yaml,
        test_yaml_defaults_and_clamping,
        test_validate_target,
        test_compute_ramp_step_50hz_and_convergence,
        test_compute_ramp_step_uniform_mode,
        test_deadband_comp_off_and_config,
        test_deadband_comp_inverse_dither_units,
        test_deadband_comp_closed_loop,
        test_py_compile,
    ]
    for fn in tests:
        fn()
        print(f"[PASS] {fn.__name__}")
    print(f"All {len(tests)} tests passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
