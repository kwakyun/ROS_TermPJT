"""실물형 서보 학습 env 키 시험 (docs/26 단계 C1, W10).

S1 새 키 없음 = 현행: servo_model/jetson 없음, 강도 1, (git 이 있으면) HEAD env.py 와 궤적 비트 동일
S2 sim.servo_preset ideal = sim.joint_deadband_rad 0 현행 경로와 궤적 비트 동일
S3 커리큘럼 강도 0 (real_fit) = preset ideal 과 궤적 비트 동일, 강도 1 은 달라짐
S4 DR 배율 [1,1] + 미측정 [0.5,0.5] = real_fit 프리셋(make_servo_model) 파라미터 동일, 기본 범위 샘플은 범위 안
S5 real_fit 이 실제로 서보 ctrl 을 바꾸고, env τg(−qfrc_bias) 가 servo_models.GravityModel 과 정지 자세에서 일치
S6 단일 소유자: servo_preset 과 joint_deadband_* 동시 사용 금지, preset 없이 DR 키 금지
S7 sim.jetson_tick 50: env._tick_physics 가 tools.sim_faults.RealisticSimRobot._jetson_physics 와 궤적 비트 동일
S8 train 보조식: bc_decay_coef (start → 0, frac 이후 0), servo_ramp_strength (frac 없음 = 1)
S9 jetson_tick time_interp 경로가 W8 hardware_interface 로 한 회차 진행
S10 exp_A_front_v2 설정: 명목 평가는 v2 액션 계약을 보존하며 서보·틱만 제거, eval_realfit은 DR 없음
S11 관절별 실측 지연을 켠 학습 env와 결함 평가 물리 경로가 20/50/100 Hz에서 비트 동일

실행: python -m tests.test_env_servo
"""
from __future__ import annotations

import copy
import subprocess
import sys
import types

import numpy as np

from pickplace.env import ROOT, PickPlaceEnv, load_config
from pickplace.train import bc_decay_coef, servo_ramp_strength

FRONT = (ROOT / "config" / "exp_A_front_v1.yaml", ROOT / "config" / "exp_A_front_v1_r1.yaml")


def _cfg(**over) -> dict:
    cfg = load_config(*FRONT)
    for k, v in over.items():
        sec, key = k.split("__")
        cfg.setdefault(sec, {})[key] = v
    return cfg


def _actions(n: int = 60, seed: int = 3) -> np.ndarray:
    rng = np.random.default_rng(seed)
    a = rng.uniform(-1.0, 1.0, size=(n, 5))
    a[: n // 2, 4] = -1.0
    a[n // 2:, 4] = 1.0
    return a


def _traj(env: PickPlaceEnv, seed: int = 0, n: int = 60) -> np.ndarray:
    env.reset(seed=seed)
    out = []
    for a in _actions(n):
        env.step(a)
        out.append(np.concatenate([env.data.qpos.copy(), env.data.ctrl.copy()]))
    return np.asarray(out)


def _load_head_env():
    """git HEAD 의 pickplace/env.py 를 pickplace 패키지 안 모듈로 로드 (없으면 None)."""
    try:
        src = subprocess.run(["git", "show", "HEAD:termproject/pickplace/env.py"], cwd=ROOT, capture_output=True,
                             text=True, encoding="utf-8", check=True).stdout
    except Exception:  # noqa: BLE001
        return None
    mod = types.ModuleType("pickplace._env_head")
    mod.__package__ = "pickplace"
    mod.__file__ = str(ROOT / "pickplace" / "env.py")
    exec(compile(src, "HEAD:pickplace/env.py", "exec"), mod.__dict__)
    return mod


def test_S1_defaults_unchanged():
    for cfg in (load_config(), _cfg()):
        env = PickPlaceEnv(config=copy.deepcopy(cfg))
        assert env.servo_model is None and env._jet is None and env.servo_strength == 1.0
        env.reset(seed=0)
        assert env.servo_model is None
    head = _load_head_env()
    if head is None:
        print("    (S1 HEAD 비교 생략: git 없음)")
        return
    for cfg in (load_config(), _cfg(), _cfg(sim__joint_deadband_rad=[0.01, 0.03, 0.04, 0.01, 0.01, 0.0])):
        a = _traj(PickPlaceEnv(config=copy.deepcopy(cfg)))
        b = _traj(head.PickPlaceEnv(config=copy.deepcopy(cfg)))
        assert np.array_equal(a, b), f"HEAD 대비 최대 차 {np.max(np.abs(a - b))}"


def test_S2_ideal_equals_zero_deadband():
    a = _traj(PickPlaceEnv(config=_cfg(sim__servo_preset="ideal")))
    b = _traj(PickPlaceEnv(config=_cfg(sim__joint_deadband_rad=0.0)))
    assert np.array_equal(a, b), f"max diff {np.max(np.abs(a - b))}"


def test_S3_strength0_equals_ideal():
    ideal = _traj(PickPlaceEnv(config=_cfg(sim__servo_preset="ideal")))
    env = PickPlaceEnv(config=_cfg(sim__servo_preset="real_fit"))
    env.set_servo_strength(0.0)
    s0 = _traj(env)
    assert np.array_equal(ideal, s0), f"max diff {np.max(np.abs(ideal - s0))}"
    env.set_servo_strength(1.0)
    s1 = _traj(env)
    assert np.max(np.abs(s1 - ideal)) > 1e-4, "강도 1 인데 ideal 과 같음"
    env.set_servo_strength(7.0)
    assert env.servo_strength == 1.0


def _fields(sv) -> dict:
    n = 6
    return {"lo": sv._as_vec(sv.band_lo_rad, n), "hi": sv._as_vec(sv.band_hi_rad, n),
            "k": sv._as_vec(sv.grav_k_rad_per_nm, n), "tau": sv._as_vec(sv.resp_tau_s, n),
            "lag": np.array([sv.lag_steps]), "dt": np.array([sv.call_dt_s]), "mode": sv.mode,
            "lag_by_joint": np.asarray(sv.lag_steps_by_joint)}


def test_S4_dr_scale1_equals_real_fit():
    from tools.servo_models import PRESET_UNMEASURED_SCALE, make_servo_model
    ref = _fields(make_servo_model("real_fit", n=6, call_hz=20.0))
    u = float(PRESET_UNMEASURED_SCALE["real_fit"])
    env = PickPlaceEnv(config=_cfg(sim__servo_preset="real_fit", randomization__servo_fit_scale=[1.0, 1.0],
                                   randomization__servo_unmeasured_range=[u, u]))
    for seed in (0, 1):
        env.reset(seed=seed)
        got = _fields(env.servo_model)
        for key in ref:
            assert np.array_equal(np.asarray(got[key]), np.asarray(ref[key])), f"{key}: {got[key]} vs {ref[key]}"
    # 기본 범위: 측정 관절은 [0.7,1.3] 배, 미측정 관절은 대칭 띠 |hi| ≤ 1 × 기준 반폭
    plain = PickPlaceEnv(config=_cfg(sim__servo_preset="real_fit"))
    env = PickPlaceEnv(config=_cfg(sim__servo_preset="real_fit", randomization__servo_fit_scale=[0.7, 1.3]))
    base = plain._servo_base
    seen = []
    for seed in range(20):
        env.reset(seed=seed)
        f = _fields(env.servo_model)
        m = ~base["unmeas"]
        for key, bk in (("lo", "lo"), ("hi", "hi"), ("tau", "tau")):
            r = np.where(np.abs(base[bk][m]) > 0, f[key][m] / np.where(base[bk][m] == 0, 1, base[bk][m]), 1.0)
            assert np.all((r >= 0.7 - 1e-12) & (r <= 1.3 + 1e-12)), (key, r)
        um = base["unmeas"]
        assert np.allclose(f["lo"][um], -f["hi"][um]) and np.all(f["hi"][um] <= base["unit_w"][um] + 1e-12)
        seen.append(f["hi"][um])
    if np.any(base["unmeas"]):
        assert np.ptp(np.asarray(seen), axis=0).min() > 0.3 * base["unit_w"][base["unmeas"]].min(), "미측정 샘플 분산 부족"
    # All arm joints are measured in the current fit. Keep a separate synthetic
    # unmeasured-joint case so the randomization branch still gets exercised.
    from unittest.mock import patch
    from tools import servo_models
    synthetic = servo_models.load_servo_fit()
    synthetic["measured"][0] = False
    with patch.object(servo_models, "load_servo_fit", return_value=synthetic):
        unmeasured = PickPlaceEnv(config=_cfg(sim__servo_preset="real_fit", randomization__servo_fit_scale=[0.7, 1.3]))
        values = []
        for seed in range(20):
            unmeasured.reset(seed=seed)
            f = _fields(unmeasured.servo_model)
            assert f["lo"][0] == -f["hi"][0]
            values.append(f["hi"][0])
        assert np.ptp(values) > 0.3 * unmeasured._servo_base["unit_w"][0]
        unmeasured.close()


def test_S5_real_fit_effect_and_gravity():
    env = PickPlaceEnv(config=_cfg(sim__servo_preset="real_fit", sim__servo_dynamics=False))
    env.reset(seed=0)
    diffs = []
    for a in _actions(30):
        env.step(a)
        diffs.append(np.max(np.abs(env.data.ctrl[env.act][:5] - env.cmd[:5])))
    assert max(diffs) > 1e-3, "real_fit 띠가 ctrl 에 아무 영향 없음"
    from tools.servo_models import GravityModel
    import mujoco
    env.reset(seed=1)
    env.data.qvel[:] = 0.0
    mujoco.mj_forward(env.model, env.data)
    tg_env = env._gravity_torque()
    tg_ref = GravityModel(n=6)(env.joint_q())
    assert np.allclose(tg_env[:5], tg_ref[:5], atol=2e-3), (tg_env, tg_ref)


def test_S6_single_owner():
    for bad in (dict(sim__servo_preset="real_fit", sim__joint_deadband_rad=0.01),
                dict(sim__servo_preset="real_fit", randomization__joint_deadband_range=[[0] * 6, [0.01] * 6]),
                dict(randomization__servo_fit_scale=[0.7, 1.3])):
        try:
            PickPlaceEnv(config=_cfg(**bad))
        except ValueError:
            continue
        raise AssertionError(f"ValueError 없음: {bad}")


def test_S7_jetson_tick_matches_sim_faults():
    from tools.sim_faults import JetsonModel, RealisticSimRobot
    cfg = _cfg(sim__servo_preset="ideal", sim__jetson_tick=50)
    env = PickPlaceEnv(config=copy.deepcopy(cfg))
    rcfg = copy.deepcopy(cfg)
    rcfg["sim"].pop("jetson_tick")
    rcfg["sim"].pop("servo_preset")
    robot = RealisticSimRobot(config=rcfg, jetson=JetsonModel({"control_hz": 50.0, "tick_sync": "off"}))
    assert env._jet is not None and env._jet.control_hz == 50.0
    env.reset(seed=4)
    robot.reset(seed=4)
    assert np.array_equal(env.data.qpos, robot.data.qpos)
    for a in _actions(50):
        env.step(a)
        robot.step_q(env.policy_target, env.grip_closed_cmd)
        assert np.array_equal(env.data.qpos, robot.data.qpos), np.max(np.abs(env.data.qpos - robot.data.qpos))
        assert np.array_equal(env.cmd, robot.cmd)
    # 100 Hz 도 생성·진행
    e100 = PickPlaceEnv(config=_cfg(sim__servo_preset="real_fit", sim__jetson_tick=100))
    e100.reset(seed=0)
    for a in _actions(10):
        e100.step(a)
    assert e100._jet.control_hz == 100.0 and e100._servo_call_hz == 100.0


def test_S8_train_schedules():
    assert bc_decay_coef(0, 1000, 0.5, 0.2) == 0.5
    assert abs(bc_decay_coef(100, 1000, 0.5, 0.2) - 0.25) < 1e-12
    assert bc_decay_coef(200, 1000, 0.5, 0.2) == 0.0 and bc_decay_coef(900, 1000, 0.5, 0.2) == 0.0
    assert servo_ramp_strength(0, 1000, None) == 1.0 and servo_ramp_strength(0, 1000, 0) == 1.0
    assert servo_ramp_strength(0, 1000, 0.3) == 0.0
    assert abs(servo_ramp_strength(150, 1000, 0.3) - 0.5) < 1e-12 and servo_ramp_strength(600, 1000, 0.3) == 1.0


def test_S9_time_interp_runs():
    env = PickPlaceEnv(config=_cfg(sim__servo_preset="real_fit", sim__jetson_tick="time_interp"))
    env.reset(seed=0)
    for a in _actions(20):
        env.step(a)
    assert env._jet.tick_sync == "time_interp" and env.steps == 20


def test_S10_v2_configs():
    from pickplace.env import deep_update
    import yaml
    v2 = load_config(*FRONT, ROOT / "config" / "exp_A_front_v2.yaml")
    env = PickPlaceEnv(config=copy.deepcopy(v2))
    assert env.servo_preset == "real_fit" and env._jet.control_hz == 100.0 and env.servo_fit_scale == [0.7, 1.3]
    assert v2["curriculum"]["servo_ramp_frac"] == 0.5 and v2["training"]["bc_decay_frac"] == 0.2
    ev = lambda name: deep_update(v2, yaml.safe_load((ROOT / "config" / name).read_text(encoding="utf-8")))  # noqa: E731
    nom = PickPlaceEnv(config=ev("exp_A_front_v2_eval_nominal.yaml"))
    assert nom.servo_model is None and nom._jet is None
    # Nominal removes plant faults, while preserving v2's commanded action
    # contract. Comparing with r1's measured contract confounds two changes.
    plain_cfg = copy.deepcopy(v2)
    plain_cfg["sim"].pop("servo_preset", None)
    plain_cfg["sim"].pop("jetson_tick", None)
    plain_cfg["randomization"].pop("servo_fit_scale", None)
    plain = PickPlaceEnv(config=plain_cfg)
    try:
        assert nom.cfg["control"] == v2["control"]
        assert np.array_equal(_traj(nom, n=40), _traj(plain, n=40))
    finally:
        plain.close()
    rf = PickPlaceEnv(config=ev("exp_A_front_v2_eval_realfit.yaml"))
    assert rf.servo_fit_scale is None and rf._jet.control_hz == 100.0
    rf.reset(seed=0)
    assert rf.servo_model.mode == "play" and rf._servo_call_hz == 100.0


def test_S11_fitted_delay_contract_env_vs_fault_robot():
    from tools.servo_models import make_servo_model
    from tools.sim_faults import JetsonModel, RealisticSimRobot
    for hz in (20., 50., 100.):
        cfg = _cfg(sim__servo_preset="real_fit", sim__jetson_tick="off" if hz == 20 else int(hz))
        env = PickPlaceEnv(config=copy.deepcopy(cfg))
        rcfg = copy.deepcopy(cfg)
        rcfg["sim"].pop("jetson_tick")
        rcfg["sim"].pop("servo_preset")
        robot = RealisticSimRobot(config=rcfg, servo=make_servo_model("real_fit", call_hz=hz),
                                 jetson=None if hz == 20 else JetsonModel({"control_hz": hz, "tick_sync": "off"}))
        try:
            env.reset(seed=4)
            robot.reset(seed=4)
            assert env.servo_model.lag_steps_by_joint == robot.servo.lag_steps_by_joint
            for action in _actions(50):
                env.step(action)
                robot.step_q(env.policy_target, env.grip_closed_cmd)
                assert np.array_equal(env.data.qpos, robot.data.qpos), (hz, np.max(np.abs(env.data.qpos - robot.data.qpos)))
                assert np.array_equal(env.data.ctrl, robot.data.ctrl)
        finally:
            env.close()
            robot.close()


def main() -> int:
    tests = [test_S1_defaults_unchanged, test_S2_ideal_equals_zero_deadband, test_S3_strength0_equals_ideal,
             test_S4_dr_scale1_equals_real_fit, test_S5_real_fit_effect_and_gravity, test_S6_single_owner,
             test_S7_jetson_tick_matches_sim_faults, test_S8_train_schedules, test_S9_time_interp_runs,
             test_S10_v2_configs, test_S11_fitted_delay_contract_env_vs_fault_robot]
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
