"""앞 접근(front_tilt) 정책의 실물 러너 이식 시험 (구 docs/24(→ docs/27 §6) Phase 4, W5).

F1 runner.by_approach 블록 선택: down 정책은 기존 runner 값 그대로, front 정책은 블록이 덮어씀
F2 ready 자세: front 는 ready_pose(cfg, kin) 경로(pitch 30°), roll 프록시 오프셋은 거부
F3 close_hold: 'contract' 이면 run_config control.close_hold 값 = env 와 같은 계산 (단일 소유자)
F4 approach_guard 계약 IK: front 에서 가드 IK 가 pitch 를 유지, down 은 기존 kin.solve 와 비트 동일
F5 복구 후퇴: front = 접근축 뒤로 40 mm·위로 20 mm (pitch 유지, roll 은 IK), down = 기존 수직 상승과 비트 동일
F7 trim_mode=carry (불감대 대안, 기본 off): 직전 명령 기준 증분의 단일 소유자
F6 real.yaml front 블록 계약: 수직 전용 보정(가드·recenter·roll 창·smooth)은 꺼짐, 닫힘축 접촉 오프셋은 공용

실행: python -m tests.test_runner_front
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml

from pickplace.controller import PolicyCore, pitch_at, ready_pose
from pickplace.env import CLOSE_HOLD_DEFAULTS, DEFAULT_MODEL, PickPlaceEnv
from pickplace.kinematics import GRIPPER_INDEX, ROLL_INDEX, ArmKinematics
from real.policy_runner import RealRunnerAdapter, runner_ready_pose, select_runner_cfg
from real.recovery import RecoveryWrapper

ROOT = Path(__file__).resolve().parents[1]
FRONT_CFG = ROOT / "runs" / "A_front_v1_r1" / "run_config.yaml"
DOWN_CFG = ROOT / "runs" / "A_sym_horiz_p90" / "run_config.yaml"
REAL_CFG = ROOT / "real" / "config" / "real.yaml"


class FakePolicy:
    def __init__(self, action=(0.0, 0.0, 0.0, 0.0, -1.0)) -> None:
        self.action = np.asarray(action, dtype=float)

    def predict(self, obs, deterministic=True):
        return self.action.copy(), None


def _load(path):
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def _kin(cfg):
    c = cfg["control"]
    return ArmKinematics(DEFAULT_MODEL, iterations=c["ik_iterations"], damping=c["ik_damping"],
                         orientation_weight=c["ik_orientation_weight"])


def _make(cfg_path, rn_over=None, action=(0.0, 0.0, 0.0, 0.0, -1.0)):
    cfg = _load(cfg_path)
    rn = select_runner_cfg(_load(REAL_CFG)["runner"], cfg)
    rn.update(rn_over or {})
    kin = _kin(cfg)
    pol = FakePolicy(action)
    core = PolicyCore(cfg, kin, pol)
    q_ready = runner_ready_pose(cfg, kin, rn)
    adapter = RealRunnerAdapter(core, kin, q_ready, rn)
    return cfg, rn, kin, pol, core, q_ready, adapter


def test_F1_select_runner_cfg():
    base = _load(REAL_CFG)["runner"]
    down = select_runner_cfg(base, _load(DOWN_CFG))
    assert "by_approach" not in down
    assert down == {k: v for k, v in base.items() if k != "by_approach"}, "down 정책은 기존 runner 값 그대로"
    front = select_runner_cfg(base, _load(FRONT_CFG))
    block = base["by_approach"]["front_tilt"]
    for k, v in block.items():
        assert front[k] == v, k
    assert "by_approach" not in front


def test_F2_front_ready_pose_and_roll_offset_rejected():
    cfg = _load(FRONT_CFG)
    kin = _kin(cfg)
    q = runner_ready_pose(cfg, kin, {"grasp_roll_offset_rad": 0.0})
    q_ref = ready_pose(cfg, _kin(cfg))
    assert np.array_equal(q, q_ref)
    _, rot = kin.site_pose(q)
    assert abs(kin.pitch_of(rot) - float(cfg["robot"]["ready_pitch_deg"])) < 1.0
    gp = kin.fk(q)["grasp_point"]
    assert np.allclose(gp, cfg["robot"]["ready_ctrl_point_xyz"], atol=2e-3)
    try:
        runner_ready_pose(cfg, kin, {"grasp_roll_offset_rad": 1.5708})
    except ValueError:
        pass
    else:
        raise AssertionError("front 정책에 roll 프록시 오프셋은 거부해야 함")


def test_F3_close_hold_contract_matches_env():
    cfg, rn, kin, pol, core, q_ready, ad = _make(FRONT_CFG, {"close_hold_q_rad": "contract"})
    ch = dict(CLOSE_HOLD_DEFAULTS)
    assert ad.close_hold_q == ch["q_thr"] and ad.close_hold_max_s == ch["max_s"]
    assert ad.close_stall_s == ch["stall_s"] and ad.close_hold_min_s == ch["min_s"]
    assert ad.close_hold_open_thresh == ch["open_thresh"] and ad.close_stall_dq == ch["stall_dq"]
    # 같은 (t, q_meas, action) 열에서 어댑터 hold 결정 = env._apply_close_hold 결정
    env = PickPlaceEnv(config=cfg)
    env.reset(seed=0)
    ad.reset()
    dt = core.dt
    q = q_ready.copy()
    grips = [0.55, 0.45, 0.35, 0.25, 0.17] + [0.15] * 12 + [0.15] * 4
    acts = [1.0] * 17 + [-1.0] * 4
    for k, (g, a4) in enumerate(zip(grips, acts)):
        q[GRIPPER_INDEX] = g
        pol.action = np.array([0.5, 0.0, 0.0, 0.0, a4])
        env.data.time = k * dt
        q_t_env = env._apply_close_hold(np.full(6, 9.0), pol.action, q)
        _, q_target, _, _, meta = ad.step(k * dt, q, np.array([0.30, 0.0]), 0.0)
        env_hold = bool(np.allclose(q_t_env[:5], q[:5]))
        assert env_hold == bool(meta["hold_close"]), (k, env_hold, meta["hold_close"])
    env.close()
    # 계약에 close_hold 가 없는 정책 → 비활성
    _, _, _, _, _, _, ad2 = _make(DOWN_CFG, {"close_hold_q_rad": "contract"})
    assert ad2.close_hold_q is None


def test_F4_guard_uses_contract_ik():
    cfg, rn, kin, pol, core, q_ready, ad = _make(FRONT_CFG, {"approach_guard_z_m": 0.055,
                                                            "approach_guard_z_slew_m": 0.0})
    core.estimator.xy = np.array([0.32, 0.03])
    tgt = np.array([0.29, 0.03, 0.03])
    q_t, err, ok = core.mapper.solve(q_ready, tgt)
    assert ok
    q_out, gm = ad._apply_approach_guard(q_t, kin.fk(q_t)["grasp_point"])
    assert gm["approach_guard"]
    _, rot = kin.site_pose(q_out)
    gp = kin.fk(q_out)["grasp_point"]
    assert abs(gp[2] - 0.055) < 2e-3
    assert abs(kin.pitch_of(rot) - pitch_at(core.mapper.ap, gp)) < 3.0, "front 가드 IK 는 pitch 계약을 지켜야 함"
    # down: 가드 결과 = 기존 kin.solve 식 (비트 동일)
    cfg, rn, kin, pol, core, q_ready, ad = _make(DOWN_CFG, {"approach_guard_z_m": 0.055,
                                                           "approach_guard_z_slew_m": 0.0})
    core.estimator.xy = np.array([0.32, 0.0])
    q_t, _ = kin.solve(q_ready, [0.30, 0.0, 0.03])
    q_out, gm = ad._apply_approach_guard(q_t, kin.fk(q_t)["grasp_point"])
    tgp = kin.fk(q_t)["grasp_point"]
    q_ref, _ = kin.solve(q_t, np.array([tgp[0], tgp[1], 0.055]))
    assert gm["approach_guard"] and np.array_equal(q_out[:5], q_ref[:5])


def _to_lift(wrapper, kin, q_low, cxy, dt):
    t = 0.0
    for _ in range(6):
        wrapper.step(t, q_low, cxy, 0.0)
        t += dt
    assert wrapper.state == "OPEN"
    q_o = q_low.copy()
    q_o[GRIPPER_INDEX] = 0.48
    _, q_tgt, _, _, meta = wrapper.step(t, q_o, cxy, 0.0)
    assert meta["recovery_state"] == "LIFT_Z08"
    return q_o, q_tgt, t + dt


def test_F5_front_retreat_geometry_and_down_unchanged():
    over = {"recovery_enabled": True, "trim_ki": 0.0, "close_hold_q_rad": None, "max_retries": 1}
    cfg, rn, kin, pol, core, q_ready, ad = _make(FRONT_CFG, over, action=(0.0, 0.0, 0.0, 0.0, 1.0))
    wr = RecoveryWrapper(ad, rn)
    assert wr.front
    q_low, _, ok = core.mapper.solve(q_ready, np.array([0.30, 0.02, 0.013]))
    assert ok
    q_low[GRIPPER_INDEX] = -0.09
    q_o, q_tgt, t = _to_lift(wr, kin, q_low, np.array([0.30, 0.02]), core.dt)
    pos, rot = kin.site_pose(q_o)
    gp = kin.fk(q_o)["grasp_point"]
    h = rot[:2, 0] / np.linalg.norm(rot[:2, 0])
    want = np.array([gp[0] - 0.04 * h[0], gp[1] - 0.04 * h[1], gp[2] + 0.02])
    got = kin.fk(q_tgt)["grasp_point"]
    assert np.linalg.norm(got - want) < 2e-3, (got, want)
    _, rot_t = kin.site_pose(q_tgt)
    assert abs(kin.pitch_of(rot_t) - 30.0) < 3.0
    assert q_tgt[GRIPPER_INDEX] == core.mapper.g_open
    # 후퇴 도달 판정: 목표 근처면 MOVE_READY
    q_r = q_tgt.copy()
    _, _, _, _, meta = wr.step(t, q_r, np.array([0.30, 0.02]), 0.0)
    assert meta["recovery_state"] == "MOVE_READY"
    # 1회 재시도 후 추가 트리거 없음
    assert wr.max_retries == 1
    # down: 기존 수직 상승 식과 비트 동일
    cfg, rn, kin, pol, core, q_ready, ad = _make(DOWN_CFG, over, action=(0.0, 0.0, 0.0, 0.0, 1.0))
    wr = RecoveryWrapper(ad, dict(rn, max_retries=3))
    assert not wr.front
    q_low, _ = kin.solve(q_ready, [0.31, 0.0, 0.02])
    q_low[GRIPPER_INDEX] = -0.09
    q_o, q_tgt, _ = _to_lift(wr, kin, q_low, np.array([0.31, 0.0]), core.dt)
    gp = kin.fk(q_o)["grasp_point"]
    q_ref, _ = kin.solve(q_o, np.array([gp[0], gp[1], 0.08]))
    q_ref[ROLL_INDEX] = q_ready[ROLL_INDEX]
    q_ref[GRIPPER_INDEX] = core.mapper.g_open
    assert np.array_equal(q_tgt, q_ref)


def test_F6_front_block_contract():
    blk = _load(REAL_CFG)["runner"]["by_approach"]["front_tilt"]
    assert blk["approach_guard_z_m"] == 0.0
    assert blk["close_hold_q_rad"] == "contract"
    assert blk["grasp_obs_recenter_enabled"] is False
    assert "grasp_jaw_contact_offset_m" not in blk, "닫힘축 접촉 오프셋은 그리퍼 좌표계 기하 → 공용 값 유지"
    assert blk["grasp_roll_window_rad"] == 0.0 and blk["grasp_roll_offset_rad"] == 0.0
    assert blk["target_smooth_alpha"] == 1.0 and blk["max_arm_target_delta_rad"] == 0.0
    assert blk["max_retries"] == 1


def test_F7_trim_carry_mode_single_owner():
    """trim_mode=carry: q_trim = 직전 명령 − 측정 (= action_base commanded), bound 넘으면 0. 계약 commanded 와 중복 거부."""
    over = {"trim_mode": "carry", "trim_carry_bound_rad": 0.06, "close_hold_q_rad": None, "freeze_vision_dist_m": 0.0,
            "approach_guard_z_m": 0.0, "recovery_enabled": False, "open_hold_q_rad": None, "release_latch_enabled": False,
            "grasp_obs_remap_enabled": False}
    cfg, rn, kin, pol, core, q_ready, ad = _make(FRONT_CFG, over, action=(0.0, 0.0, 0.0, 0.0, -1.0))
    ad.reset()
    q = q_ready.copy()
    cxy = np.array([0.30, 0.0])
    q_cmd1, _, _, _, m1 = ad.step(0.0, q, cxy, 0.0)
    assert np.allclose(m1["q_trim"][:5], 0.0)
    q_cmd1 = q_cmd1.copy()
    q_cmd1[:5] = q[:5] + np.array([0.01, -0.02, 0.015, 0.0, 0.0])   # 불감대 안의 직전 명령을 흉내
    ad._q_cmd_prev = q_cmd1[:5].copy()
    q_cmd2, q_t2, _, _, m2 = ad.step(core.dt, q, cxy, 0.0)        # 불감대: 측정이 그대로
    assert np.allclose(m2["q_trim"][:5], q_cmd1[:5] - q[:5])
    assert np.allclose(q_cmd2[:5], q_t2[:5] + (q_cmd1[:5] - q[:5]))
    q_far = q.copy()
    q_far[2] += 0.2                                                  # bound 초과 → 측정 기준 복귀
    _, _, _, _, m3 = ad.step(2 * core.dt, q_far, cxy, 0.0)
    assert np.allclose(m3["q_trim"][:5], 0.0)
    cfg2 = _load(FRONT_CFG)
    cfg2["control"]["action_base"] = "commanded"
    try:
        RealRunnerAdapter(PolicyCore(cfg2, _kin(cfg2), FakePolicy()), kin, q_ready, dict(rn))
    except ValueError:
        pass
    else:
        raise AssertionError("trim_mode=carry 와 control.action_base=commanded 이중 적용은 거부해야 함")


def _commanded(cfg_path, bound=0.12):
    """임시 run_config: 정책 계약만 commanded 로 바꾼 사본 경로."""
    import tempfile
    cfg = _load(cfg_path)
    cfg["control"]["action_base"] = "commanded"
    cfg["control"]["action_base_bound_rad"] = bound
    f = tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False, encoding="utf-8")
    yaml.safe_dump(cfg, f, allow_unicode=True)
    f.close()
    return Path(f.name)


def test_F8_commanded_contract_disables_integral_trim():
    """W11 단일 소유: 정책 계약 commanded 이면 commanded 기준이 유일한 적분기 → 러너 integral trim 은 0 으로 강제(사유 기록).
    measured 정책은 real.yaml trim_ki 그대로."""
    _, rn, _, _, _, _, ad = _make(FRONT_CFG, {"trim_mode": "integral"})
    assert ad.commanded_base is False and ad.trim_disabled_reason is None
    assert ad.trim_ki == float(rn["trim_ki"]) and ad.trim_ki > 0.0
    p = _commanded(FRONT_CFG)
    try:
        _, rn2, _, _, _, _, ad2 = _make(p, {"trim_mode": "integral"})
        assert ad2.commanded_base is True
        assert ad2.trim_ki == 0.0 and "single integrator" in ad2.trim_disabled_reason
        assert float(rn2["trim_ki"]) > 0.0, "real.yaml 값 자체는 바꾸지 않는다(공유 블록)"
    finally:
        p.unlink()


class _ScriptPolicy:
    def __init__(self, seq) -> None:
        self.seq = [np.asarray(a, dtype=float) for a in seq]
        self.k = 0

    def predict(self, obs, deterministic=True):
        return self.seq[min(self.k, len(self.seq) - 1)].copy(), None


def test_F9_commanded_base_matches_env_through_close_hold():
    """W11 같은 기준: env 는 close_hold 적용 뒤 policy_target 을 다음 증분 기준으로 쓴다.
    러너(PolicyCore.last_target)도 어댑터의 닫힘 대기가 덮어쓴 팔 목표로 동기화돼야 대기 구간에서 기준이 같다."""
    p = _commanded(FRONT_CFG)
    try:
        cfg = _load(p)
        seq = ([(0.3, 0.0, -0.5, 0.0, -1.0)] * 8 + [(0.4, 0.2, -0.4, 0.3, 1.0)] * 25
               + [(0.0, -0.2, 0.5, -0.2, 1.0)] * 15)
        over = {"close_hold_q_rad": "contract", "freeze_vision_dist_m": 0.0, "approach_guard_z_m": 0.0,
                "recovery_enabled": False, "open_hold_q_rad": None, "release_latch_enabled": False,
                "grasp_obs_remap_enabled": False, "target_smooth_alpha": 1.0, "max_arm_target_delta_rad": 0.0,
                "carry_max_z_m": 0.0, "carry_parallax_correction": False,
                "grasp_min_z_m": 0.0, "post_release_slew_rad": 0.0, "post_place_auto_ready": False}
        rn = select_runner_cfg(_load(REAL_CFG)["runner"], cfg)
        rn.update(over)
        kin = _kin(cfg)
        pol = _ScriptPolicy(seq)
        core = PolicyCore(cfg, kin, pol)
        env = PickPlaceEnv(config=_load(p))
        env.reset(seed=3)
        ad = RealRunnerAdapter(core, kin, env.joint_q().copy(), rn)
        ad.reset()
        held, max_d = 0, 0.0
        for k, a in enumerate(seq):
            pol.k = k
            q = env.joint_q().copy()
            cube = env.data.xpos[env.cube_body_id][:2].copy() if hasattr(env, "cube_body_id") else np.array([0.3, 0.0])
            _, _, _, _, meta = ad.step(float(env.data.time), q, cube, 0.0)
            h0 = env.close_hold_steps
            env.step(np.asarray(a, dtype=float))
            assert bool(meta["hold_close"]) == (env.close_hold_steps > h0), f"step {k}: 대기 판정 불일치"
            held += int(meta["hold_close"])
            max_d = max(max_d, float(np.max(np.abs(core.last_target[:5] - env.policy_target[:5]))))
        assert held >= 3, f"닫힘 대기 구간이 생겨야 시험이 의미 있음 (held={held})"
        assert max_d < 1e-9, f"commanded 기준 불일치 max {max_d:.3e}"
    finally:
        p.unlink()


def test_F10_front_p25_retry_time_reset_and_ready_tolerances():
    """front_tilt (A_front_p25_h1) 는 재시도 time_fraction 리셋과 ready/start 허용오차를 켜고, down/미설정은 기본값 유지."""
    real_rn = _load(REAL_CFG)["runner"]
    front_p25_cfg_path = ROOT / "runs" / "A_front_p25_h1" / "run_config.yaml"
    front_p25_cfg = _load(front_p25_cfg_path)
    rn_front = select_runner_cfg(real_rn, front_p25_cfg)
    assert rn_front["recovery_reset_time_fraction"] is True
    assert rn_front["ready_tol_rad"] == 0.065
    assert rn_front["start_ready_tol_rad"] == 0.10

    _, _, _, _, _, _, ad_front = _make(front_p25_cfg_path)
    wr_front = RecoveryWrapper(ad_front, rn_front)
    assert ad_front.ready_tol_rad == 0.065
    assert ad_front.start_ready_tol_rad == 0.10
    assert wr_front.reset_time_on_retry is True
    assert wr_front.ready_tol_rad == 0.065
    assert wr_front.start_ready_tol_rad == 0.10

    down_v8_cfg_path = ROOT / "runs" / "A_sym_v8" / "run_config.yaml"
    down_v8_cfg = _load(down_v8_cfg_path)
    rn_down = select_runner_cfg(real_rn, down_v8_cfg)
    assert "recovery_reset_time_fraction" not in rn_down
    assert "ready_tol_rad" not in rn_down
    assert "start_ready_tol_rad" not in rn_down

    _, _, _, _, _, _, ad_down = _make(down_v8_cfg_path)
    wr_down = RecoveryWrapper(ad_down, rn_down)
    assert ad_down.ready_tol_rad == 0.05
    assert ad_down.start_ready_tol_rad == 0.08
    assert wr_down.reset_time_on_retry is False
    assert wr_down.ready_tol_rad == 0.05
    assert wr_down.start_ready_tol_rad == 0.08

    # 빈 오버라이드(필수 max_target_jump_rad 만 제공 / 빈 dict)에서도 기본값 유지
    kin_empty = _kin(down_v8_cfg)
    core_empty = PolicyCore(down_v8_cfg, kin_empty, FakePolicy())
    q_ready_empty = ready_pose(down_v8_cfg, kin_empty)
    ad_empty = RealRunnerAdapter(core_empty, kin_empty, q_ready_empty, {"max_target_jump_rad": 0.35})
    wr_empty = RecoveryWrapper(ad_empty, {})
    assert ad_empty.ready_tol_rad == 0.05
    assert ad_empty.start_ready_tol_rad == 0.08
    assert wr_empty.reset_time_on_retry is False
    assert wr_empty.ready_tol_rad == 0.05
    assert wr_empty.start_ready_tol_rad == 0.08


def test_F11_ref_model_trim_hysteresis_and_all_off():
    """front_tilt (A_front_p25_h1) ref_model 트림 계약·히스테리시스·슬루 제한·reset·trim_ki=0 비활성 검증."""
    front_p25_cfg_path = ROOT / "runs" / "A_front_p25_h1" / "run_config.yaml"
    real_rn = _load(REAL_CFG)["runner"]
    rn_front = select_runner_cfg(real_rn, _load(front_p25_cfg_path))
    assert rn_front["trim_mode"] == "ref_model"
    assert rn_front["trim_ki"] == 3.5

    _, _, _, _, _, _, ad_cfg = _make(front_p25_cfg_path)
    assert ad_cfg.trim_mode == "ref_model"
    assert ad_cfg.trim_ki == 3.5
    assert ad_cfg.trim_disabled_reason is None
    assert ad_cfg.ref_trim_engage_rad == 0.018
    assert ad_cfg.ref_trim_hold_rad == 0.004
    assert ad_cfg.ref_trim_slew_rad == 0.004

    over = {
        "close_hold_q_rad": None,
        "freeze_vision_dist_m": 0.0,
        "approach_guard_z_m": 0.0,
        "recovery_enabled": False,
        "open_hold_q_rad": None,
        "release_latch_enabled": False,
        "grasp_obs_remap_enabled": False,
        "target_smooth_alpha": 1.0,
        "max_arm_target_delta_rad": 0.0,
    }
    _, _, _, _, core, q_ready, ad = _make(front_p25_cfg_path, over, action=(0.0, 0.0, 0.0, 0.0, -1.0))
    ad.reset()
    cxy = np.array([0.30, 0.0])
    dt = core.dt

    # 1) step 0 초기화: _ref_q 설정, q_trim == 0
    _, _, _, _, m0 = ad.step(0.0, q_ready, cxy, 0.0)
    assert np.allclose(m0["q_trim"][:5], 0.0)
    assert ad._ref_q is not None
    assert not np.any(ad._ref_engaged)

    # 2) 작은 추종 오차(0.012 rad < 0.018): 히스테리시스 미개입 → q_trim[:5] == 0
    for k in range(1, 6):
        q_small = q_ready.copy()
        q_small[:5] = ad._ref_q.copy()
        q_small[1] -= 0.012
        _, _, _, _, mk = ad.step(k * dt, q_small, cxy, 0.0)
        assert not np.any(ad._ref_engaged)
        assert np.allclose(mk["q_trim"][:5], 0.0)

    # 3) 큰 추종 오차(0.035 rad > 0.018): 히스테리시스 진입 + 틱당 변화량 <= ref_trim_slew_rad(0.004)
    prev_trim = np.zeros(5, dtype=float)
    for k in range(6, 10):
        q_large = q_ready.copy()
        q_large[:5] = ad._ref_q.copy()
        q_large[1] -= 0.035
        _, _, _, _, mk = ad.step(k * dt, q_large, cxy, 0.0)
        assert ad._ref_engaged[1]
        delta_trim = mk["q_trim"][:5] - prev_trim
        assert np.all(np.abs(delta_trim) <= ad.ref_trim_slew_rad + 1e-12)
        assert delta_trim[1] > 0.0
        prev_trim = mk["q_trim"][:5].copy()
    assert prev_trim[1] > 0.0

    # 히스테리시스 유지 구간(0.004 < 0.010 < 0.018): 이미 진입한 관절은 계속 적분, hold 이하(0.003)에서는 정지 유지
    q_mid = q_ready.copy()
    q_mid[:5] = ad._ref_q.copy()
    q_mid[1] -= 0.010
    _, _, _, _, m_mid = ad.step(10 * dt, q_mid, cxy, 0.0)
    assert m_mid["q_trim"][1] > prev_trim[1]
    assert m_mid["q_trim"][1] - prev_trim[1] <= ad.ref_trim_slew_rad + 1e-12
    prev_mid = m_mid["q_trim"][1]

    q_hold = q_ready.copy()
    q_hold[:5] = ad._ref_q.copy()
    q_hold[1] -= 0.003
    _, _, _, _, m_hold = ad.step(11 * dt, q_hold, cxy, 0.0)
    assert abs(m_hold["q_trim"][1] - prev_mid) <= 1e-12

    # reset() 으로 q_trim, _ref_q, _ref_engaged 초기화
    ad.reset()
    assert np.allclose(ad.q_trim, 0.0)
    assert ad._ref_q is None
    assert not np.any(ad._ref_engaged)

    # 4) trim_ki = 0.0 이면 ref_model 비활성(q_trim[:5] == 0)
    _, _, _, _, core_off, q_ready_off, ad_off = _make(
        front_p25_cfg_path, dict(over, trim_ki=0.0), action=(0.0, 0.0, 0.0, 0.0, -1.0)
    )
    assert ad_off.trim_mode == "ref_model" and ad_off.trim_ki == 0.0
    ad_off.reset()
    ad_off.step(0.0, q_ready_off, cxy, 0.0)
    q_large_off = q_ready_off.copy()
    q_large_off[1] -= 0.035
    for k in range(1, 4):
        _, _, _, _, mo = ad_off.step(k * core_off.dt, q_large_off, cxy, 0.0)
        assert np.allclose(mo["q_trim"][:5], 0.0)
        assert ad_off._ref_q is None
        assert not np.any(ad_off._ref_engaged)


if __name__ == "__main__":
    n = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            n += 1
            print("PASS", name)
    print(f"{n}/{n} PASS")
