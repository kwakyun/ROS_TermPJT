"""front_tilt IK 시험 (구 docs/24(→ docs/27 §6) Phase 2-1, W4).

K1 기본 approach="down" 은 명시 인자와 무인자가 비트 단위로 같다(기존 정책·실물 로그 재생 불변)
K2 front_tilt: 시작 영역·운반·목표 위치에서 위치 오차 < 0.5 mm, pitch 오차 < 0.5°, φ=0(닫힘축 수평), 해 가족 유지
K3 front_tilt 연속 경로(warm start): 5 mm 간격 관절 증분 < 0.1 rad (W2 운반 경로 기준 0.08)
K4 φ 지정: phi_of 가 요청값과 같고, 제어점 오프셋 인자가 FK 와 일치
K5 잘못된 approach / pitch 없음은 ValueError

실행: python -m tests.test_kinematics_front
"""
from __future__ import annotations

import sys

import numpy as np

from pickplace.env import ROOT
from pickplace.kinematics import ArmKinematics

SCENE = ROOT / "models" / "pickplace_scene_bracket.xml"
POINTS = [(0.27, 0.0), (0.30, 0.0), (0.33, 0.0), (0.30, 0.06), (0.30, -0.06), (0.27, 0.06), (0.33, -0.06), (0.39, 0.0)]


def _kin(scene=SCENE) -> ArmKinematics:
    return ArmKinematics(scene, iterations=40, damping=0.02, orientation_weight=0.015)


def test_K1_down_default_bitwise():
    kin = _kin(ROOT / "models" / "pickplace_scene.xml")
    rng = np.random.default_rng(0)
    for _ in range(50):
        q = np.array([0.0, 0.3, 0.0, 1.3, 0.0, 0.55]) + rng.normal(0, 0.2, 6)
        tgt = np.array([rng.uniform(0.2, 0.4), rng.uniform(-0.1, 0.1), rng.uniform(0.0, 0.1)])
        q1, e1 = kin.solve(q, tgt)
        q2, e2 = kin.solve(q, tgt, approach="down")
        assert np.array_equal(q1, q2) and e1 == e2


def test_K2_front_tilt_reaches_workspace():
    kin = _kin()
    zc = -0.0048495945 + 0.0125
    for xy in POINTS:
        for z in (zc, zc + 0.05):
            tgt = np.array([xy[0], xy[1], z])
            q, err = kin.solve_multi(tgt, 30.0)
            _, rot = kin.site_pose(q)
            assert err < 5e-4, f"{tgt} err {err * 1000:.2f} mm"
            assert kin.last_pitch_err_deg < 0.5, f"{tgt} pitch err {kin.last_pitch_err_deg:.2f}"
            assert abs(rot[2, 2]) < 1e-2, "closing axis must be horizontal at phi=0"
            assert kin.family_ok(q, tgt)


def test_K3_front_tilt_path_continuity():
    kin = _kin()
    zc = -0.0048495945 + 0.0125 + 0.05
    a, b = np.array([0.30, 0.0, zc]), np.array([0.39, 0.0, zc])
    q, _ = kin.solve_multi(a, 30.0)
    max_dq = 0.0
    n = int(np.ceil(np.linalg.norm(b - a) / 0.005))
    for s in np.linspace(0, 1, n + 1)[1:]:
        q2, err = kin.solve(q, a + s * (b - a), "front_tilt", 30.0)
        assert err < 5e-4 and kin.last_pitch_err_deg < 0.5
        max_dq = max(max_dq, float(np.max(np.abs(q2[:5] - q[:5]))))
        q = q2
    assert max_dq < 0.1, f"joint increment {max_dq:.3f} rad per 5 mm"


def test_K4_phi_and_offset():
    kin = _kin()
    tgt = np.array([0.30, 0.02, 0.03])
    q0, _ = kin.solve_multi(tgt, 30.0)
    q, err = kin.solve(q0, tgt, "front_tilt", 30.0, phi_deg=12.0, iterations=150)
    _, rot = kin.site_pose(q)
    assert err < 5e-4 and abs(kin.phi_of(rot) - 12.0) < 0.5
    off = np.array([-0.010, 0.0, 0.028])
    q, err = kin.solve(q0, tgt, "front_tilt", 30.0, offset=off, iterations=150)
    pos, rot = kin.site_pose(q)
    assert np.linalg.norm(kin.grasp_point_from_pose(pos, rot, off) - tgt) < 5e-4


def test_K5_bad_args():
    kin = _kin()
    for kw in ({"approach": "side"}, {"approach": "front_tilt"}):
        try:
            kin.solve(np.zeros(6), [0.3, 0, 0.03], **kw)
        except ValueError:
            continue
        raise AssertionError(f"{kw} should raise")


def main() -> int:
    tests = [test_K1_down_default_bitwise, test_K2_front_tilt_reaches_workspace, test_K3_front_tilt_path_continuity,
             test_K4_phi_and_offset, test_K5_bad_args]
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
