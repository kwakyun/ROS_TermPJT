"""관절 속도 제한 방식(control.joint_rate_limit: per_joint | uniform) 시험 — 구 docs/24(→ docs/27 §6) Phase 5-1.

실행: python -m tests.test_rate_limit
"""
from __future__ import annotations

import copy
import sys

import numpy as np
import yaml

from pickplace.env import ROOT, PickPlaceEnv, rate_limited_delta

RUN = "A_sym_horiz_p90"     # 기존(per_joint) 학습 정책 — 고정 행동 시험의 들어올림까지 진행용
RUN_CFG = ROOT / "runs" / RUN / "run_config.yaml"


def _cfg(mode: str | None) -> dict:
    cfg = yaml.safe_load(RUN_CFG.read_text(encoding="utf-8"))
    cfg = copy.deepcopy(cfg)
    cfg["control"].pop("joint_rate_limit", None)
    if mode is not None:
        cfg["control"]["joint_rate_limit"] = mode
    return cfg


def _rollout(mode: str | None, n: int = 60, seed: int = 3):
    env = PickPlaceEnv(config=_cfg(mode))
    env.reset(seed=seed)
    rng = np.random.default_rng(123)
    rec = []
    for _ in range(n):
        a = rng.uniform(-1.0, 1.0, size=5)
        cmd0 = env.cmd.copy()
        env.step(a)
        rec.append((cmd0, env.policy_target.copy(), env.cmd.copy(), env.vmax * env.dt, env.data.qpos.copy()))
    return rec


def test_R1_per_joint_default_bitwise_unchanged():
    """키 없음 == per_joint == 기존 식 cmd + clip(target − cmd, ±lim) (비트 단위)."""
    rec_none = _rollout(None)
    rec_pj = _rollout("per_joint")
    for (c0, tgt, c1, lim, qp), (_, _, c1b, _, qpb) in zip(rec_none, rec_pj):
        legacy = c0 + np.clip(tgt - c0, -lim, lim)
        assert np.array_equal(c1, legacy), "default path must equal legacy per-joint clip bitwise"
        assert np.array_equal(c1, c1b) and np.array_equal(qp, qpb)
    d = np.random.default_rng(0).normal(0, 0.05, size=(500, 6))
    lim = np.array([0.0175, 0.0175, 0.0175, 0.0225, 0.0275, 0.03])
    for row in d:
        assert np.array_equal(rate_limited_delta(row, lim, "per_joint"), np.clip(row, -lim, lim))


def test_R2_uniform_preserves_direction_one_joint_over():
    lim = np.array([0.0175, 0.0175, 0.0175, 0.0225, 0.0275, 0.03])
    d = np.array([0.004, 0.035, -0.006, 0.010, 0.08, -0.08])     # shoulder_lift 만 2배 초과
    pj = rate_limited_delta(d, lim, "per_joint")
    un = rate_limited_delta(d, lim, "uniform")
    s = 0.035 / 0.0175
    assert np.allclose(un[:4], d[:4] / s, atol=1e-15)
    assert abs(un[1] - lim[1]) < 1e-15
    cos = lambda a, b: float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))  # noqa: E731
    assert cos(un[:4], d[:4]) > 1.0 - 1e-12
    assert cos(pj[:4], d[:4]) < 0.995                     # 관절별 clip 은 방향이 바뀐다
    assert np.array_equal(un[4:], pj[4:])                # wrist_roll, gripper 는 개별 clip
    small = np.array([0.001, -0.002, 0.003, -0.004, 0.005, 0.006])
    assert np.array_equal(rate_limited_delta(small, lim, "uniform"), small)   # 한계 이내면 그대로
    try:
        rate_limited_delta(d, lim, "bogus")
    except ValueError:
        pass
    else:
        raise AssertionError("unknown mode must raise")


def test_R3_uniform_env_matches_validated_formula():
    """env 의 uniform 램프가 진단에서 검증한 UniformScaleEnv 계산식(구 docs/24(→ docs/27 §6) §2.5)과 같다."""
    for c0, tgt, c1, lim, _ in _rollout("uniform"):
        q_t = tgt.copy()
        d = q_t[:4] - c0[:4]
        s = float(np.max(np.abs(d) / lim[:4]))
        if s > 1.0:
            q_t[:4] = c0[:4] + d / s
        legacy = c0 + np.clip(q_t - c0, -lim, lim)
        assert np.allclose(c1, legacy, atol=1e-15, rtol=0.0)


def test_R4_const_action_plant_seed3_amplitude():
    """고정 행동(dx .34, dz .10) seed 3: uniform 높이 진폭 ≤ 0.05 mm, 증분 교대 없음."""
    from pickplace.evaluate import load_policy
    from tools.jitter_plant_test import trial
    cfg = yaml.safe_load(RUN_CFG.read_text(encoding="utf-8"))
    model = load_policy(ROOT / "runs" / RUN / "policy_final.zip", cfg["training"]["algorithm"])
    const = [0.34, 0.0, 0.10, 0.0, 1.0]
    z_pj, rev_pj, inc_pj = trial(model, cfg, 3, const, uniform=False)
    z_u, rev_u, inc_u = trial(model, cfg, 3, const, uniform=True)
    print(f"  [R4] per_joint zosc={z_pj:.3f} mm lift_rev={rev_pj:.2f}/s inc={inc_pj}")
    print(f"  [R4] uniform   zosc={z_u:.3f} mm lift_rev={rev_u:.2f}/s inc={inc_u}")
    assert z_u <= 0.05, f"uniform amplitude {z_u:.3f} mm > 0.05 mm"
    assert z_pj > 4 * z_u
    inc = np.asarray(inc_u, float)
    assert float(np.max(inc) - np.min(inc)) < 0.1 * float(np.mean(np.abs(inc))), "lift increments alternate"


def main() -> int:
    tests = [test_R1_per_joint_default_bitwise_unchanged, test_R2_uniform_preserves_direction_one_joint_over,
             test_R3_uniform_env_matches_validated_formula, test_R4_const_action_plant_seed3_amplitude]
    failed = 0
    for fn in tests:
        try:
            fn()
            print(f"[PASS] {fn.__name__}")
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"[FAIL] {fn.__name__}: {exc}")
    print(f"{len(tests) - failed}/{len(tests)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
