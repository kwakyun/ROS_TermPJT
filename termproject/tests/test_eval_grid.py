"""tools.eval_grid 시험 (고정 포즈 격자·고정 관측 편향 훅).

G1 고정 시작: set_start 의 (x, y, yaw) 가 reset 후 물리 큐브 위치·info.start_* 에 그대로 적용된다
G2 고정 편향(DR 꺼짐): 물리 큐브 위치는 편향 0 환경과 비트 동일, 카메라 측정·추정·지연 버퍼만 +[dx, dy]
   (reset 의 초기 관측 포함), 같은 행동으로 몇 스텝 진행해도 유지된다
G3 DR 켜짐 + 지연: replace 는 무작위 bias 를 대체, add 는 같은 시드의 무작위 bias 에 가산.
   지연 3 스텝 동안 관측되는 측정은 초기(편향 포함) 측정이다
G4 동결 run 폴더 출력 거부(--out 없이 --run A_front_p25_h1)
G5 플래그 정의: 빈 닫힘·잡고 미개방
G6 시드 모드: per_pose 는 포즈마다 seed+i(관절 관측 편향 추출이 포즈마다 다름), fixed 는 모두 같은 시드

실행: python -m tests.test_eval_grid
"""
from __future__ import annotations

import copy
import sys
from types import SimpleNamespace

import numpy as np
import yaml

from pickplace.env import ROOT, PickPlaceEnv
from tools.eval_grid import FlagRecorder, GridEnv, main as grid_main, pose_seed

FROZEN_CFG = yaml.safe_load((ROOT / "runs" / "A_front_p25_h1" / "run_config.yaml").read_text(encoding="utf-8"))
BIAS = np.array([0.008, 0.0])


def _cfg(dr_enabled: bool = False, delay: int = 0) -> dict:
    cfg = copy.deepcopy(FROZEN_CFG)
    dr = cfg["randomization"]
    dr["enabled"] = dr_enabled
    if dr_enabled:
        dr.update(obs_pos_noise_m=0.0, obs_yaw_noise_rad=0.0, obs_dropout_prob=0.0,
                  occlusion_radius_m=0.0, obs_delay_steps=[delay, delay])
    return cfg


def test_G1_fixed_start():
    env = GridEnv(config=_cfg())
    for x, y, yaw_deg in ((0.338, 0.055, 44.0), (0.270, -0.055, -44.0), (0.360, 0.0, 25.0)):
        env.set_start(x, y, np.radians(yaw_deg))
        _, info = env.reset(seed=0)
        assert np.allclose(info["start_xy"], [x, y], atol=1e-12), info["start_xy"]
        assert abs(np.degrees(info["start_yaw"]) - yaw_deg) < 1e-9
        assert np.allclose(env.cube_pos()[:2], [x, y], atol=1e-3), env.cube_pos()
        assert abs(np.degrees(env.cube_yaw()) - yaw_deg) < 0.5, np.degrees(env.cube_yaw())


def test_G2_bias_obs_only():
    e0, e1 = GridEnv(config=_cfg()), GridEnv(config=_cfg(), obs_bias_xy=BIAS)
    for e in (e0, e1):
        e.set_start(0.330, 0.0, 0.0)
    o0, _ = e0.reset(seed=0)
    o1, _ = e1.reset(seed=0)
    assert np.array_equal(e0.cube_pos(), e1.cube_pos())
    assert np.allclose(np.asarray(e1._dr["bias_xy"]), BIAS)
    assert np.allclose(e1._obs_cache["meas_xy"] - e0._obs_cache["meas_xy"], BIAS, atol=1e-9)
    assert np.allclose(e1._obs_cache["meas_xy"] - e1.cube_pos()[:2], BIAS, atol=1e-9)   # 초기 관측에 이미 포함
    assert np.allclose((e1._obs_cache["cube_est"] - e0._obs_cache["cube_est"])[:2], BIAS, atol=1e-9)
    assert all(np.allclose(m1[0] - m0[0], BIAS, atol=1e-9) for m0, m1 in zip(e0._meas_queue, e1._meas_queue))
    assert not np.array_equal(o0, o1)
    act = np.array([0.3, 0.1, -0.2, 0.0, -1.0])
    for _ in range(10):
        e0.step(act)
        e1.step(act)
        assert np.array_equal(e0.cube_pos(), e1.cube_pos())
        assert np.array_equal(e0.joint_q(), e1.joint_q())
        assert np.allclose(e1._obs_cache["meas_xy"] - e0._obs_cache["meas_xy"], BIAS, atol=1e-9)


def test_G3_dr_replace_add_and_delay():
    delay = 3
    ref = PickPlaceEnv(config=_cfg(True, delay))
    rep = GridEnv(config=_cfg(True, delay), obs_bias_xy=BIAS, obs_bias_mode="replace")
    add = GridEnv(config=_cfg(True, delay), obs_bias_xy=BIAS, obs_bias_mode="add")
    opts = {"cube_xy": [0.300, 0.0], "cube_yaw": 0.3}
    ref.reset(seed=5, options=opts)
    rep.reset(seed=5, options=opts)
    add.reset(seed=5, options=opts)
    rnd = np.asarray(ref._dr["bias_xy"])
    assert np.linalg.norm(rnd) > 0.0                      # DR 무작위 편향이 실제로 존재
    assert np.allclose(rep._dr["bias_xy"], BIAS)
    assert np.allclose(add._dr["bias_xy"], rnd + BIAS)
    assert np.array_equal(ref.cube_pos(), rep.cube_pos())
    assert rep._dr["delay"] == delay
    xy0 = rep.cube_pos()[:2].copy()
    assert np.allclose(rep._obs_cache["meas_xy"] - xy0, BIAS, atol=1e-9)
    # 큐브를 밀어 움직이도록 정면으로 낮게 전진 → 지연된 측정 = (delay 스텝 전 참값) + 고정 편향
    trues = [xy0]
    act = np.array([1.0, 0.0, -1.0, 0.0, -1.0])
    for _ in range(130):
        rep.step(act)
        trues.append(rep.cube_pos()[:2].copy())
        expect = trues[max(0, len(trues) - 1 - delay)] + BIAS
        assert np.allclose(rep._obs_cache["meas_xy"], expect, atol=1e-9), (rep._obs_cache["meas_xy"], expect)
        q = list(rep._meas_queue)
        for j, m in enumerate(q):
            assert np.allclose(m[0] - trues[len(trues) - len(q) + j], BIAS, atol=1e-9)
    assert np.linalg.norm(trues[-1] - xy0) > 0.02, "큐브가 움직이지 않으면 지연 검증이 무의미하다"
    assert np.linalg.norm(rep._obs_cache["meas_xy"] - BIAS - trues[-1]) > 1e-4   # 지연이 실제로 작동


def test_G4_refuse_frozen_dir():
    try:
        grid_main(["--run", "A_front_p25_h1", "--which", "final", "--x", "0.3"])
    except SystemExit as exc:
        assert "동결" in str(exc), exc
    else:
        raise AssertionError("frozen run dir write was not refused")


def test_G5_flag_definitions():
    def env_seq(states):
        rec = FlagRecorder()
        tr = SimpleNamespace(ever_lifted=False)
        env = SimpleNamespace(grip_closed_cmd=False, tracker=tr)
        for closed, lifted in states:
            env.grip_closed_cmd, tr.ever_lifted = closed, lifted
            rec(env, {})
        return rec.flags(env, {"max_stage": 1, "success": False, "drops": 0})
    f = env_seq([(False, False), (True, False), (True, False)])
    assert f["closed"] and not f["lifted"] and f["empty_close"] and not f["held_no_open"]
    f = env_seq([(True, False), (True, True), (True, True)])
    assert f["lifted"] and not f["opened"] and f["held_no_open"] and not f["empty_close"]
    f = env_seq([(True, False), (True, True), (False, True)])
    assert f["opened"] and not f["held_no_open"]


def test_G6_seed_mode():
    assert [pose_seed(0, i, "per_pose") for i in range(3)] == [0, 1, 2]
    assert [pose_seed(5, i, "fixed") for i in range(3)] == [5, 5, 5]
    env = GridEnv(config=_cfg())
    env.set_start(0.300, 0.0, 0.0)
    draws = []
    for i in range(2):
        env.reset(seed=pose_seed(0, i, "per_pose"))
        draws.append(np.asarray(env._dr["joint_obs_bias"]).copy())
    assert np.any(draws[0] != 0.0) and not np.allclose(draws[0], draws[1])   # DR 꺼져도 회차마다 추출됨
    env.reset(seed=0)
    assert np.array_equal(env._dr["joint_obs_bias"], draws[0])


def main() -> int:
    tests = [test_G1_fixed_start, test_G2_bias_obs_only, test_G3_dr_replace_add_and_delay,
             test_G4_refuse_frozen_dir, test_G5_flag_definitions, test_G6_seed_mode]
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
