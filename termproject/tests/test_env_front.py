"""앞 접근 환경·제어 시험 (구 docs/24(→ docs/27 §6) Phase 2-2·2-3·2-4, W4).

E1 새 키 기본값: 기본 설정은 approach down·기존 장면·close_hold 없음, 새 보상 항은 0
E2 front_tilt 설정: 실형상 장면 로드, 고정 조 박스가 손가락 접촉에 포함, ready 자세 pitch 30°/φ 0, 관측 차원 불변
E3 front_tilt ActionMapper: 임의 행동 후에도 pitch 30° 유지(표 구간 r ≥ 0.205), Δyaw 무시(φ=0)
E4 close_hold: 닫힘 명령 동안 팔 목표가 닫기 시작 관절값으로 고정, 열림 명령이면 해제
E5 PolicyCore(실물 경로) mapper == env mapper (front_tilt 설정, 비트 단위)
E6 보상 새 항: 가중치를 주면 해당 상황에서 음수, 0 이면 0
E7 앞 접근 시연 전문가 3/3 성공 (scripted_check 축약)
E8 서보 불감대(sim.joint_deadband_rad): 기본 None, 지정 시 불감대 미만 명령 변화는 ctrl 을 바꾸지 않음,
   randomization.joint_deadband_range 는 회차마다 범위 안에서 추출
E9 control.action_base: 기본 measured(=None), commanded 면 불감대 안에서도 작은 반복 행동이 목표를 누적해 서보가 움직임.
   PolicyCore.step 도 같은 기준(last_target)을 쓴다

실행: python -m tests.test_env_front
"""
from __future__ import annotations

import sys

import numpy as np

from pickplace.controller import PolicyCore
from pickplace.env import ROOT, PickPlaceEnv, load_config
from pickplace.reward import staged_reward

FRONT = ROOT / "config" / "exp_A_front_v1.yaml"


def _front_env(**over) -> PickPlaceEnv:
    cfg = load_config(FRONT)
    for k, v in over.items():
        sec, key = k.split("__")
        cfg[sec][key] = v
    return PickPlaceEnv(config=cfg)


def test_E1_defaults_unchanged():
    env = PickPlaceEnv(config=load_config())
    assert not env.mapper.front and env.close_hold_cfg is None
    assert env.model.nbody == PickPlaceEnv(config=load_config(ROOT / "config" / "exp_A_sym.yaml")).model.nbody
    env.reset(seed=0)
    _, _, _, _, info = env.step(np.zeros(5))
    for k in ("grasp_motion", "finger_push", "hover", "action_rate"):
        assert info["reward_terms"][k] == 0.0


def test_E2_front_scene_and_ready():
    env = _front_env()
    names = {env.model.geom(g).name for g in env.fixed_jaw}
    assert {"fixed_finger_box1", "fixed_palm_box"} <= names
    q = env._ready_pose()
    _, rot = env.kin.site_pose(q)
    assert abs(env.kin.pitch_of(rot) - 30.0) < 0.5 and abs(env.kin.phi_of(rot)) < 0.5
    assert np.linalg.norm(env.kin.fk(q)["grasp_point"] - np.array([0.24, 0.0, 0.08])) < 1e-3
    assert env.observation_space.shape == PickPlaceEnv(config=load_config(ROOT / "config" / "exp_A_sym_horiz_p90.yaml")).observation_space.shape


def test_E3_front_mapper_holds_pitch():
    env = _front_env()
    env.reset(seed=1)
    rng = np.random.default_rng(1)
    for _ in range(60):
        a = rng.uniform(-1, 1, 5)
        a[0] = abs(a[0])           # 바깥쪽으로 (r ≥ 0.205 구간 유지)
        a[4] = -1
        env.step(a)
        q = env.joint_q()
        _, rot = env.kin.site_pose(q)
        gp = env.kin.fk(q)["grasp_point"]
        if np.hypot(gp[0] - 0.0388353, gp[1]) > 0.21:
            assert abs(env.kin.pitch_of(rot) - 30.0) < 2.0, env.kin.pitch_of(rot)
            assert abs(env.kin.phi_of(rot)) < 2.0


def test_E4_close_hold():
    env = _front_env()
    env.reset(seed=2)
    for _ in range(5):
        env.step(np.array([0.5, 0, -0.5, 0, -1]))
    q0 = env.joint_q()
    env.step(np.array([1.0, 1.0, 1.0, 0, 1.0]))          # 닫기 시작 + 이동 요청
    assert np.allclose(env.policy_target[:5], q0[:5]), "arm must hold while closing"
    env.step(np.array([1.0, 1.0, 1.0, 0, -1.0]))          # 열면 해제
    assert not np.allclose(env.policy_target[:5], q0[:5])
    assert env.close_hold_steps >= 1


def test_E5_policycore_mapper_parity():
    env = _front_env()
    core = PolicyCore(env.cfg, env.kin, model=None)
    env.reset(seed=3)
    rng = np.random.default_rng(3)
    for _ in range(40):
        a = rng.uniform(-1, 1, 5)
        q = env.joint_q()
        qe, _ = env.action_to_joint_target(a, q)
        qc, _ = core.mapper(a, q)
        assert np.array_equal(qe, qc)
        env.step(a)


def test_E6_reward_terms():
    cfg = dict(load_config()["reward"])
    s = {"grasp_point": np.zeros(3), "cube_pos": np.array([0.3, 0, 0.0]), "goal_xy": np.array([0.39, 0.0]),
         "grasped": False, "lifted": False, "clearance": 0.0, "on_floor": True, "inside_goal": False,
         "released": False, "ever_lifted": False, "hold_fraction": 0.0, "cube_yaw": 0.0, "gripper_yaw": 0.0,
         "push_displacement": 0.0, "action": np.ones(5), "prev_action": np.zeros(5), "success": False,
         "failure": False, "grasp_motion_m": 0.003, "finger_push_m": 0.002, "hover_s": 4.0}
    _, t0 = staged_reward(s, cfg, "base")
    assert all(t0[k] == 0.0 for k in ("grasp_motion", "finger_push", "hover", "action_rate"))
    cfg.update(grasp_motion_penalty=0.02, finger_push_penalty_per_m=5.0, hover_penalty=0.03, action_rate_penalty=0.02)
    _, t1 = staged_reward(s, cfg, "base")
    assert abs(t1["grasp_motion"] + 0.04) < 1e-12          # min(3 mm / 1 mm, 2) × 0.02
    assert abs(t1["finger_push"] + 0.01) < 1e-12
    assert t1["hover"] == -0.03 and abs(t1["action_rate"] + 0.04) < 1e-12


def test_E7_front_expert_short():
    from pickplace.train import front_demo_action, new_front_state
    env = _front_env()
    ok = 0
    for seed in (0, 3, 9):
        env.reset(seed=seed)
        st, done = new_front_state(), False
        while not done:
            _, _, te, tr, info = env.step(front_demo_action(env, st))
            done = te or tr
        ok += info["is_success"]
    assert ok == 3, f"front expert {ok}/3"


def test_E8_deadband():
    assert PickPlaceEnv(config=load_config()).deadband_fixed is None
    cfg = load_config(FRONT)
    cfg["sim"]["joint_deadband_rad"] = [0.015, 0.030, 0.040, 0.015, 0.015, 0.0]
    env = PickPlaceEnv(config=cfg)
    env.reset(seed=0)
    ctrl0 = env.data.ctrl[env.act].copy()
    env.step(np.array([0.05, 0.0, 0.0, 0.0, -1.0]))      # 0.4 mm 요청 → 관절 증분 < 불감대
    assert np.array_equal(env.data.ctrl[env.act][:4], ctrl0[:4])
    for _ in range(10):
        env.step(np.array([1.0, 0.0, 0.0, 0.0, -1.0]))
    assert not np.array_equal(env.data.ctrl[env.act][:4], ctrl0[:4])
    cfg = load_config(FRONT)
    cfg["randomization"]["joint_deadband_range"] = [[0.0] * 6, [0.04] * 6]
    env = PickPlaceEnv(config=cfg)
    draws = []
    for seed in range(3):
        env.reset(seed=seed)
        draws.append(env.deadband.copy())
    assert all(np.all((d >= 0) & (d <= 0.04)) for d in draws) and not np.array_equal(draws[0], draws[1])


def test_E9_action_base():
    from pickplace.controller import action_base
    cfg = load_config(FRONT)
    assert action_base(cfg, np.zeros(6), np.ones(6)) is None
    cfg["control"]["action_base"] = "commanded"
    env = PickPlaceEnv(config=cfg)
    env.reset(seed=0)
    # env 는 직전 policy_target 을 기준으로 넘긴다: 같은 행동을 반복하면 목표가 측정값과 무관하게 누적된다
    t1, _ = env.action_to_joint_target(np.array([0.03, 0, 0, 0, -1.0]), env.joint_q())
    env.steps, env.policy_target = 1, t1
    t2, _ = env.action_to_joint_target(np.array([0.03, 0, 0, 0, -1.0]), env.joint_q())
    gp1, gp2 = env.kin.fk(t1)["grasp_point"], env.kin.fk(t2)["grasp_point"]
    assert abs((gp2[0] - gp1[0]) - 0.03 * env.act_scale[0]) < 2e-4, (gp1, gp2)
    core = PolicyCore(cfg, env.kin, model=None)
    q = env.joint_q()
    b = action_base(cfg, q, q + 0.01)
    assert np.allclose(b[:5], q[:5] + 0.01) and b[5] == q[5]
    assert np.array_equal(action_base(cfg, q, q + 0.1)[:5], q[:5])       # bound 0.06 초과 → 측정값
    assert core.last_target is None


def main() -> int:
    tests = [test_E1_defaults_unchanged, test_E2_front_scene_and_ready, test_E3_front_mapper_holds_pitch,
             test_E4_close_hold, test_E5_policycore_mapper_parity, test_E6_reward_terms, test_E7_front_expert_short, test_E8_deadband,
             test_E9_action_base]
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
