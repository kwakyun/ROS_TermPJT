"""Joint observation DR, gripper open boost, diagonal spawn yaw, and p25 stage configs tests.

Run: python -m tests.test_env_joint_obs_dr
"""
from __future__ import annotations

import copy
import subprocess
import sys
import types

import numpy as np
import yaml

from pickplace.controller import PolicyCore, action_base
from pickplace.env import ROOT, PickPlaceEnv, _vec6, load_config
from pickplace.geometry import fold_quarter
from pickplace.kinematics import GRIPPER_INDEX
from pickplace.train import front_demo_action, new_front_state
from tools.check_runner_parity import LinearPolicy

FRONT = ROOT / "config" / "exp_A_front_v1.yaml"
FRONT_R1 = ROOT / "config" / "exp_A_front_v1_r1.yaml"
FRONT_V2 = ROOT / "config" / "exp_A_front_v2.yaml"
FRONT_V2_NOM = ROOT / "config" / "exp_A_front_v2_eval_nominal.yaml"
FRONT_P25 = ROOT / "config" / "exp_A_front_p25.yaml"
FRONT_P25_S1 = ROOT / "config" / "exp_A_front_p25_stage1.yaml"
FRONT_P25_S2 = ROOT / "config" / "exp_A_front_p25_stage2_servo.yaml"


def _actions(n: int = 30, seed: int = 3) -> np.ndarray:
    rng = np.random.default_rng(seed)
    a = rng.uniform(-1.0, 1.0, size=(n, 5))
    a[: n // 2, 4] = -1.0
    a[n // 2 :, 4] = 1.0
    return a


def _load_head_env():
    """Load pickplace/env.py from git HEAD inside pickplace package if available."""
    try:
        src = subprocess.run(
            ["git", "show", "HEAD:termproject/pickplace/env.py"],
            cwd=ROOT, capture_output=True, text=True, encoding="utf-8", check=True,
        ).stdout
    except Exception:  # noqa: BLE001
        return None
    mod = types.ModuleType("pickplace._env_head_dr")
    mod.__package__ = "pickplace"
    mod.__file__ = str(ROOT / "pickplace" / "env.py")
    exec(compile(src, "HEAD:pickplace/env.py", "exec"), mod.__dict__)
    return mod


def test_vec6_helper():
    assert np.array_equal(_vec6(None), np.zeros(6, dtype=float))
    assert np.array_equal(_vec6(0.03), np.full(6, 0.03, dtype=float))
    seq = [0.01, 0.02, 0.03, 0.04, 0.05, 0.06]
    out = _vec6(seq)
    assert out.shape == (6,) and np.array_equal(out, np.asarray(seq, dtype=float))
    for bad in ([0.1, 0.2], [[0.1] * 6], "not_a_vec", True, {"a": 1}):
        try:
            _vec6(bad)
        except ValueError:
            continue
        raise AssertionError(f"expected ValueError for {bad!r}")


def test_defaults_bitwise_unchanged():
    head = _load_head_env()
    cfgs = [
        load_config(),
        load_config(FRONT),
        load_config(FRONT, FRONT_R1, FRONT_V2, FRONT_V2_NOM),
    ]
    for base_cfg in cfgs:
        env_cur = PickPlaceEnv(config=copy.deepcopy(base_cfg))
        zero_cfg = copy.deepcopy(base_cfg)
        zero_cfg.setdefault("randomization", {}).update({
            "joint_obs_bias_rad": [0.0] * 6,
            "joint_obs_noise_rad": 0.0,
            "gripper_open_boost_range": None,
            "spawn_diag_yaw_prob": 0.0,
        })
        env_zero = PickPlaceEnv(config=zero_cfg)
        env_ref = head.PickPlaceEnv(config=copy.deepcopy(base_cfg)) if head is not None else None
        try:
            acts = _actions(25, seed=11)
            for seed in range(5):
                obs_c, _ = env_cur.reset(seed=seed)
                obs_z, _ = env_zero.reset(seed=seed)
                assert {"joint_obs_bias", "joint_obs_noise", "grip_open_boost"} <= set(env_cur._dr.keys())
                assert np.array_equal(obs_c, obs_z)
                assert np.array_equal(env_cur.start["cube_xy"], env_zero.start["cube_xy"])
                assert env_cur.start["cube_yaw"] == env_zero.start["cube_yaw"]
                if env_ref is not None:
                    obs_r, _ = env_ref.reset(seed=seed)
                    assert np.array_equal(obs_c, obs_r), f"HEAD reset obs diff {np.max(np.abs(obs_c - obs_r))}"
                    assert np.array_equal(env_cur.start["cube_xy"], env_ref.start["cube_xy"])
                    assert env_cur.start["cube_yaw"] == env_ref.start["cube_yaw"]
                for a in acts:
                    oc, _, tc, trc, _ = env_cur.step(a)
                    oz, _, tz, trz, _ = env_zero.step(a)
                    assert np.array_equal(oc, oz) and tc == tz and trc == trz
                    if env_ref is not None:
                        or_, _, tr, trr, _ = env_ref.step(a)
                        assert np.array_equal(oc, or_), f"HEAD step obs diff {np.max(np.abs(oc - or_))}"
                        assert tc == tr and trc == trr
                    if tc or trc:
                        break
        finally:
            env_cur.close()
            env_zero.close()
            if env_ref is not None:
                env_ref.close()


def test_joint_obs_dr_and_policycore_parity():
    base_cfg = load_config(FRONT, FRONT_P25)
    dr_cfg = copy.deepcopy(base_cfg)
    assert not dr_cfg["randomization"].get("enabled", False)
    dr_cfg["control"]["action_base"] = "commanded"
    dr_cfg["control"]["action_base_bound_rad"] = 0.12
    dr_cfg["randomization"].update({
        "joint_obs_bias_rad": [0.02, 0.04, 0.04, 0.04, 0.04, 0.015],
        "joint_obs_noise_rad": [0.003, 0.005, 0.005, 0.005, 0.005, 0.003],
    })
    base_cfg["control"]["action_base"] = "commanded"
    base_cfg["control"]["action_base_bound_rad"] = 0.12

    env_base = PickPlaceEnv(config=base_cfg)
    env_dr = PickPlaceEnv(config=dr_cfg)
    try:
        model = LinearPolicy(env_dr.observation_space.shape[0])
        core = PolicyCore(dr_cfg, env_dr.kin, model)
        for seed in (0, 3):
            obs_b, _ = env_base.reset(seed=seed)
            obs_d, _ = env_dr.reset(seed=seed)
            assert not np.allclose(obs_d, obs_b), "joint obs DR must perturb obs relative to baseline"
            q_obs0 = env_dr._obs_cache["q_obs"]
            assert not np.allclose(q_obs0, env_dr.joint_q())
            assert np.all((q_obs0 >= env_dr.kin.ranges[:, 0]) & (q_obs0 <= env_dr.kin.ranges[:, 1]))

        obs, _ = env_dr.reset(seed=3)
        core.reset()
        commanded_base = str(dr_cfg.get("control", {}).get("action_base", "measured")) == "commanded"
        max_obs = 0.0
        max_q = 0.0
        for _ in range(60):
            act, _ = model.predict(obs, deterministic=True)
            q_env, _ = env_dr.action_to_joint_target(act, env_dr.joint_q())
            q_meas = env_dr.joint_q()
            base = action_base(dr_cfg, q_meas, core.last_target)
            q_core, _ = core.mapper(act, q_meas) if base is None else core.mapper(act, q_meas, base)
            core.last_target = q_core.copy()
            max_q = max(max_q, float(np.max(np.abs(q_core - q_env))))
            held0 = env_dr.close_hold_steps
            obs, _, term, trunc, _ = env_dr.step(act)
            if env_dr.close_hold_steps > held0 and commanded_base:
                core.last_target[:5] = env_dr.policy_target[:5]
            core.grip_closed_cmd = bool(act[4] > 0)
            core.steps = env_dr.steps
            c = env_dr._obs_cache
            core_obs = core.observe(c["q_obs"], c["meas_xy"], c["meas_yaw"])
            max_obs = max(max_obs, float(np.max(np.abs(core_obs - obs))))
            if term or trunc:
                break
        assert max_obs < 1e-5 and max_obs == 0.0, f"max_obs={max_obs}"
        assert max_q < 1e-9 and max_q == 0.0, f"max_q={max_q}"
    finally:
        env_base.close()
        env_dr.close()


def test_gripper_open_boost_range():
    cfg = load_config(FRONT, FRONT_P25)
    cfg["randomization"]["gripper_open_boost_range"] = [0.05, 0.06]
    env = PickPlaceEnv(config=cfg)
    try:
        boosts = []
        for seed in range(5):
            env.reset(seed=seed)
            boost = env._dr["grip_open_boost"]
            boosts.append(boost)
            assert 0.05 <= boost <= 0.06, boost
            assert 0.60 <= env.cmd[GRIPPER_INDEX] <= 0.61, env.cmd[GRIPPER_INDEX]
            assert 0.60 <= env.policy_target[GRIPPER_INDEX] <= 0.61, env.policy_target[GRIPPER_INDEX]
            assert 0.60 - 1e-3 <= env.joint_q()[GRIPPER_INDEX] <= 0.61 + 1e-3, env.joint_q()[GRIPPER_INDEX]

            env.step(np.array([0.2, 0.0, 0.0, 0.0, -1.0]))
            assert 0.60 <= env.policy_target[GRIPPER_INDEX] <= 0.61, env.policy_target[GRIPPER_INDEX]
            env.step(np.array([0.0, 0.0, 0.0, 0.0, 0.0]))
            assert 0.60 <= env.policy_target[GRIPPER_INDEX] <= 0.61, env.policy_target[GRIPPER_INDEX]
            env.step(np.array([0.0, 0.0, 0.0, 0.0, 1.0]))
            assert env.policy_target[GRIPPER_INDEX] == cfg["robot"]["gripper_closed_rad"]
        assert np.ptp(boosts) > 0.0
    finally:
        env.close()


def test_spawn_diag_yaw_prob():
    base_cfg = load_config(FRONT, FRONT_P25)
    diag_cfg = copy.deepcopy(base_cfg)
    diag_cfg["randomization"]["spawn_diag_yaw_prob"] = 1.0
    zero_cfg = copy.deepcopy(base_cfg)
    zero_cfg["randomization"]["spawn_diag_yaw_prob"] = 0.0

    env_base = PickPlaceEnv(config=base_cfg)
    env_zero = PickPlaceEnv(config=zero_cfg)
    env_diag = PickPlaceEnv(config=diag_cfg)
    try:
        for seed in range(5):
            env_base.reset(seed=seed)
            env_zero.reset(seed=seed)
            assert np.array_equal(env_base.start["cube_xy"], env_zero.start["cube_xy"])
            assert env_base.start["cube_yaw"] == env_zero.start["cube_yaw"]

        for seed in range(20):
            env_diag.reset(seed=seed)
            assert abs(fold_quarter(env_diag.start["cube_yaw"])) >= np.radians(29.0), env_diag.start["cube_yaw"]
            assert abs(fold_quarter(env_diag.cube_yaw())) >= np.radians(29.0), env_diag.cube_yaw()
    finally:
        env_base.close()
        env_zero.close()
        env_diag.close()


def test_p25_stage_configs_and_demo():
    cfg_s1 = load_config(FRONT, FRONT_R1, FRONT_P25, FRONT_P25_S1)
    env_s1 = PickPlaceEnv(config=cfg_s1)
    try:
        ok = 0
        for seed in range(10):
            env_s1.reset(seed=seed)
            st, done = new_front_state(), False
            while not done:
                _, _, te, tr, info = env_s1.step(front_demo_action(env_s1, st))
                done = te or tr
            ok += int(info["is_success"])
        assert ok >= 8, f"front_demo_action on p25_stage1 succeeded {ok}/10 (< 8)"
    finally:
        env_s1.close()

    s2_raw = yaml.safe_load(FRONT_P25_S2.read_text(encoding="utf-8"))
    cfg_s2 = load_config(FRONT, FRONT_R1, FRONT_P25, FRONT_P25_S1, FRONT_P25_S2)
    env_s2 = PickPlaceEnv(config=cfg_s2)
    try:
        assert env_s2.servo_preset == "real_fit"
        assert env_s2._jet is not None and env_s2._jet.control_hz == 50.0
        assert env_s2.servo_fit_scale == s2_raw["randomization"]["servo_fit_scale"]
        assert cfg_s2["control"]["action_base_bound_rad"] == s2_raw["control"]["action_base_bound_rad"]
        assert cfg_s2["curriculum"]["servo_ramp_frac"] == s2_raw["curriculum"]["servo_ramp_frac"]
        assert cfg_s2["training"]["bc_decay_frac"] == s2_raw["training"]["bc_decay_frac"]
        env_s2.reset(seed=0)
        for a in _actions(10):
            env_s2.step(a)
    finally:
        env_s2.close()


def main() -> int:
    tests = [
        test_vec6_helper,
        test_defaults_bitwise_unchanged,
        test_joint_obs_dr_and_policycore_parity,
        test_gripper_open_boost_range,
        test_spawn_diag_yaw_prob,
        test_p25_stage_configs_and_demo,
    ]
    failed = 0
    for fn in tests:
        try:
            fn()
            print(f"[PASS] {fn.__name__}")
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"[FAIL] {fn.__name__}: {type(exc).__name__}: {exc}")
    print(f"{len(tests) - failed}/{len(tests)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
