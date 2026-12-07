"""CubeEstimator 화이트박스 단위 시험 (E1~E8).

실행: python -m tests.test_estimator
"""
from __future__ import annotations

import csv
import math
import sys

import numpy as np
import yaml

from pickplace.env import DEFAULT_CONFIG, DEFAULT_MODEL, ROOT
from pickplace.geometry import wrap_pi
from pickplace.kinematics import JOINT_NAMES, ArmKinematics
from pickplace.observation import CubeEstimator


def _load_task_params() -> tuple[float, float]:
    cfg = yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    t = cfg["task"]
    rest_z = float(t["surface_z_m"]) + float(t["cube_half_size_m"])
    grasp_detect = float(cfg["robot"]["grasp_detect_rad"])
    return rest_z, grasp_detect


REST_Z, GRASP_DETECT_RAD = _load_task_params()


def test_E1_ungrasped_visible() -> None:
    """안 잡힘 + 보임 -> xy = 측정값, z = rest_z, yaw = 측정 yaw."""
    est = CubeEstimator(rest_z=REST_Z)
    meas_xy = np.array([0.305, -0.012], dtype=float)
    gp = np.array([0.240, 0.000, 0.085], dtype=float)
    xyz, yaw = est.update(meas_xy, 0.42, grasped=False, grasp_point=gp, gripper_yaw=0.1, gripper_q=0.55)
    meas_xy[0] = 0.999  # 입력 배열 변경이 내부 상태에 영향 주지 않는지 확인
    assert np.allclose(xyz, [0.305, -0.012, REST_Z], atol=1e-9), xyz
    assert abs(yaw - 0.42) < 1e-9, yaw
    assert est.visible is True
    assert est._grasp_offset is None


def test_E2_ungrasped_invisible() -> None:
    """안 잡힘 + 안 보임 -> 마지막 xy 유지 / 최초부터 안 보이면 grasp_point xy 로 초기화."""
    est = CubeEstimator(rest_z=REST_Z)
    gp0 = np.array([0.250, 0.015, 0.080], dtype=float)
    xyz0, yaw0 = est.update(None, None, grasped=False, grasp_point=gp0, gripper_yaw=0.2, gripper_q=0.55)
    assert np.allclose(xyz0, [0.250, 0.015, REST_Z], atol=1e-9), xyz0
    assert abs(yaw0 - 0.0) < 1e-9, yaw0
    assert est.visible is False

    # 관측 후 소실 -> 마지막 관측 xy, yaw 유지
    est.update([0.302, -0.021], 0.35, grasped=False, grasp_point=gp0, gripper_yaw=0.2, gripper_q=0.55)
    gp1 = np.array([0.285, 0.030, 0.045], dtype=float)
    xyz1, yaw1 = est.update(None, None, grasped=False, grasp_point=gp1, gripper_yaw=-0.3, gripper_q=0.50)
    assert np.allclose(xyz1, [0.302, -0.021, REST_Z], atol=1e-9), xyz1
    assert abs(yaw1 - 0.35) < 1e-9, yaw1
    assert est.visible is False


def test_E3_grasped_visible_clamp() -> None:
    """잡힘 + 보임 -> offset = meas - gp, |offset| > 0.020 이면 길이 클램프."""
    gp = np.array([0.300, 0.000, 0.025], dtype=float)

    # 클램프 이내
    est_in = CubeEstimator(rest_z=REST_Z)
    xyz_in, _ = est_in.update([0.310, 0.005], 0.1, grasped=True, grasp_point=gp, gripper_yaw=0.0, gripper_q=0.10)
    assert np.allclose(est_in._grasp_offset, [0.010, 0.005], atol=1e-9), est_in._grasp_offset
    assert np.allclose(xyz_in, [0.310, 0.005, 0.025], atol=1e-9), xyz_in

    # 클램프 초과: (0.030, 0.040), norm=0.050 -> (0.012, 0.016), norm=0.020
    est_clamped = CubeEstimator(rest_z=REST_Z)
    xyz_cl, _ = est_clamped.update([0.330, 0.040], 0.1, grasped=True, grasp_point=gp, gripper_yaw=0.0, gripper_q=0.10)
    assert np.allclose(est_clamped._grasp_offset, [0.012, 0.016], atol=1e-9), est_clamped._grasp_offset
    assert abs(np.linalg.norm(est_clamped._grasp_offset) - 0.020) < 1e-9
    assert np.allclose(xyz_cl, [0.312, 0.016, 0.025], atol=1e-9), xyz_cl


def test_E4_grasped_visible_ema_and_yaw_wrap() -> None:
    """잡힘 + 보임: gripper_q > 0.22 덮어쓰기 / <= 0.22 이면 0.5 지수 평활 + yaw wrap_pi."""
    est = CubeEstimator(rest_z=REST_Z)
    gp = np.array([0.300, 0.000, 0.030], dtype=float)

    # 초기 오프셋 설정
    est.update([0.310, 0.000], 0.2, grasped=True, grasp_point=gp, gripper_yaw=0.0, gripper_q=0.30)
    assert np.allclose(est._grasp_offset, [0.010, 0.000], atol=1e-9)

    # gripper_q = 0.25 > 0.22 -> 덮어쓰기
    est.update([0.300, 0.010], 3.0, grasped=True, grasp_point=gp, gripper_yaw=0.0, gripper_q=0.25)
    assert np.allclose(est._grasp_offset, [0.000, 0.010], atol=1e-9), est._grasp_offset
    assert abs(est._grasp_yaw_offset - 3.0) < 1e-9, est._grasp_yaw_offset

    # gripper_q = 0.22 (경계, <= 0.22) -> 0.5 지수 평활, ±pi 경계 wrap_pi 검증
    xyz, yaw = est.update([0.310, 0.010], -3.0, grasped=True, grasp_point=gp, gripper_yaw=0.0, gripper_q=0.22)
    expected_off = np.array([0.005, 0.010], dtype=float)
    expected_yaw = wrap_pi(3.0 + 0.5 * wrap_pi(-3.0 - 3.0))
    assert np.allclose(est._grasp_offset, expected_off, atol=1e-9), est._grasp_offset
    assert abs(wrap_pi(yaw - expected_yaw)) < 1e-9, (yaw, expected_yaw)
    assert abs(abs(yaw) - math.pi) < 0.2, f"expected near ±pi wrap, got {yaw}"
    assert np.allclose(xyz, [0.305, 0.010, 0.030], atol=1e-9), xyz


def test_E5_grasped_invisible_offset_init() -> None:
    """잡힘 + 안 보임 + offset 없음 -> 직전 self.xy 기준 offset 생성(클램프 포함), z = gp[2]."""
    # 1) 클램프 이내
    est = CubeEstimator(rest_z=REST_Z)
    est.update([0.308, 0.002], 0.10, grasped=False, grasp_point=np.array([0.290, 0.000, 0.050]), gripper_yaw=0.0)
    gp1 = np.array([0.300, 0.000, 0.015], dtype=float)
    xyz1, yaw1 = est.update(None, None, grasped=True, grasp_point=gp1, gripper_yaw=0.05, gripper_q=0.40)
    assert np.allclose(est._grasp_offset, [0.008, 0.002], atol=1e-9), est._grasp_offset
    assert np.allclose(xyz1, [0.308, 0.002, 0.015], atol=1e-9), xyz1
    assert abs(yaw1 - 0.10) < 1e-9, yaw1

    # 다음 스텝: 이미 offset 있음 -> gp 이동 따라 추정값 이동
    gp2 = np.array([0.315, -0.001, 0.022], dtype=float)
    xyz2, yaw2 = est.update(None, None, grasped=True, grasp_point=gp2, gripper_yaw=0.25, gripper_q=0.20)
    assert np.allclose(xyz2, [0.323, 0.001, 0.022], atol=1e-9), xyz2
    assert abs(wrap_pi(yaw2 - 0.30)) < 1e-9, yaw2

    # 2) 클램프 초과
    est_far = CubeEstimator(rest_z=REST_Z)
    est_far.update([0.350, 0.000], 0.0, grasped=False, grasp_point=np.array([0.300, 0.000, 0.050]), gripper_yaw=0.0)
    xyz_far, _ = est_far.update(None, None, grasped=True, grasp_point=gp1, gripper_yaw=0.0, gripper_q=0.40)
    assert np.allclose(est_far._grasp_offset, [0.020, 0.000], atol=1e-9), est_far._grasp_offset
    assert np.allclose(xyz_far, [0.320, 0.000, 0.015], atol=1e-9), xyz_far

    # 3) self.xy 가 None 인 채 grasped=True, meas_xy=None 진입
    est_none = CubeEstimator(rest_z=REST_Z)
    xyz_none, _ = est_none.update(None, None, grasped=True, grasp_point=gp1, gripper_yaw=0.0, gripper_q=0.40)
    assert np.allclose(est_none._grasp_offset, [0.0, 0.0], atol=1e-9), est_none._grasp_offset
    assert np.allclose(xyz_none, [0.300, 0.000, 0.015], atol=1e-9), xyz_none


def test_E6_grasp_to_ungrasp_empty_close() -> None:
    """잡힘 -> 안 잡힘 전환(빈 닫힘) 시 _grasp_offset 초기화, xy 는 잡힘 구간 마지막 추정값 유지."""
    est = CubeEstimator(rest_z=REST_Z)
    est.update([0.308, 0.0005], 0.04, grasped=False, grasp_point=np.array([0.300, 0.0, 0.030]), gripper_yaw=0.0)
    est.update(None, None, grasped=True, grasp_point=np.array([0.302, 0.0, 0.013]), gripper_yaw=0.0, gripper_q=0.50)
    xyz_last_grasp, _ = est.update(None, None, grasped=True, grasp_point=np.array([0.320, 0.0, 0.009]),
                                   gripper_yaw=0.0, gripper_q=0.0)
    assert np.allclose(xyz_last_grasp, [0.326, 0.0005, 0.009], atol=1e-9), xyz_last_grasp

    # 빈 닫힘 판정: grasped=False, 여전히 가려져 있음(meas_xy=None)
    xyz_ungrasp, _ = est.update(None, None, grasped=False, grasp_point=np.array([0.320, 0.0, 0.015]),
                                gripper_yaw=0.0, gripper_q=-0.08)
    assert est._grasp_offset is None
    assert est.visible is False
    assert np.allclose(est.xy, [0.326, 0.0005], atol=1e-9), est.xy
    assert np.allclose(xyz_ungrasp, [0.326, 0.0005, REST_Z], atol=1e-9), xyz_ungrasp

    # 이후 팔이 움직여도 비가시 상태면 마지막 xy 고정 유지
    xyz_after, _ = est.update(None, None, grasped=False, grasp_point=np.array([0.280, 0.020, 0.050]),
                              gripper_yaw=0.0, gripper_q=-0.08)
    assert np.allclose(xyz_after, [0.326, 0.0005, REST_Z], atol=1e-9), xyz_after


def test_E7_day1_replay() -> dict:
    """1일차 trial1 시퀀스 재현: 빈 닫힘 후 est xy 가 로그의 (0.3257, 0.0005) 와 1 mm 이내 일치."""
    csv_path = ROOT / "logs" / "real" / "20261130_214814_trial1.csv"
    rows = list(csv.DictReader(csv_path.open(encoding="utf-8")))
    assert len(rows) > 0, f"empty log: {csv_path}"

    kin = ArmKinematics(DEFAULT_MODEL)
    est = CubeEstimator(rest_z=REST_Z)

    grip_closed_cmd = False
    ever_grasped = False
    grasp_start_t = None
    grasp_start_gp_xy = None
    last_grasp_gp_xy = None
    last_vis_xy = None
    ungrasp_t = None
    ungrasp_xy = None
    max_xy_diff_mm = 0.0
    max_z_diff_mm = 0.0
    grasped_mismatches = 0

    for r in rows:
        t = float(r["t"])
        q = np.array([float(r[f"q_{n}"]) for n in JOINT_NAMES], dtype=float)
        fk = kin.fk(q)
        vis = int(r["cube_visible"]) == 1
        meas_xy = np.array([float(r["cube_x"]), float(r["cube_y"])], dtype=float) if vis else None
        meas_yaw = float(r["cube_yaw"]) if vis else None
        if vis:
            last_vis_xy = meas_xy.copy()

        grasped = bool(grip_closed_cmd and q[5] > GRASP_DETECT_RAD)
        if grasped != (int(r["grasped_est"]) == 1):
            grasped_mismatches += 1
        if grasped:
            if not ever_grasped:
                grasp_start_t = t
                grasp_start_gp_xy = fk["grasp_point"][:2].copy()
            ever_grasped = True
            last_grasp_gp_xy = fk["grasp_point"][:2].copy()
        elif ever_grasped and ungrasp_t is None:
            ungrasp_t = t

        cube_xyz, _ = est.update(meas_xy, meas_yaw, grasped, fk["grasp_point"], fk["gripper_yaw"], float(q[5]))
        if ungrasp_t == t:
            ungrasp_xy = cube_xyz[:2].copy()

        log_est = np.array([float(r["est_x"]), float(r["est_y"]), float(r["est_z"])], dtype=float)
        max_xy_diff_mm = max(max_xy_diff_mm, float(np.linalg.norm(cube_xyz[:2] - log_est[:2]) * 1000.0))
        max_z_diff_mm = max(max_z_diff_mm, float(abs(cube_xyz[2] - log_est[2]) * 1000.0))

        grip_closed_cmd = float(r["a_grip"]) > 0.0

    final_log_xy = np.array([float(rows[-1]["est_x"]), float(rows[-1]["est_y"])], dtype=float)
    final_xy = est.xy.copy()
    final_err_mm = float(np.linalg.norm(final_xy - final_log_xy) * 1000.0)
    ungrasp_err_mm = float(np.linalg.norm(ungrasp_xy - final_log_xy) * 1000.0)
    drift_from_last_vis_mm = float(np.linalg.norm(final_xy - last_vis_xy) * 1000.0)

    assert grasped_mismatches == 0, f"grasped mismatch count: {grasped_mismatches}"
    assert ever_grasped and ungrasp_t is not None, "did not observe grasp -> ungrasp transition"
    assert final_err_mm < 1.0, f"final est xy {final_xy} vs log {final_log_xy} err={final_err_mm:.3f} mm"
    assert max_xy_diff_mm < 1.0, f"max xy diff across replay = {max_xy_diff_mm:.3f} mm"
    return {
        "grasp_start_t": grasp_start_t,
        "ungrasp_t": ungrasp_t,
        "last_vis_xy": [round(float(last_vis_xy[0]), 5), round(float(last_vis_xy[1]), 5)],
        "grasp_start_gp_xy": [round(float(grasp_start_gp_xy[0]), 5), round(float(grasp_start_gp_xy[1]), 5)],
        "last_grasp_gp_xy": [round(float(last_grasp_gp_xy[0]), 5), round(float(last_grasp_gp_xy[1]), 5)],
        "replay_final_xy": [round(float(final_xy[0]), 5), round(float(final_xy[1]), 5)],
        "log_final_xy": [round(float(final_log_xy[0]), 5), round(float(final_log_xy[1]), 5)],
        "final_err_mm": round(final_err_mm, 4),
        "ungrasp_err_mm": round(ungrasp_err_mm, 4),
        "drift_from_last_vis_mm": round(drift_from_last_vis_mm, 4),
        "max_xy_diff_mm": round(max_xy_diff_mm, 4),
        "max_z_diff_mm": round(max_z_diff_mm, 4),
        "rows": len(rows),
    }


def test_E8_reset() -> None:
    """reset() 후 모든 상태 초기화 (xy None, offset None, visible False)."""
    est = CubeEstimator(rest_z=REST_Z)
    est.update([0.305, 0.010], 0.4, grasped=True, grasp_point=np.array([0.300, 0.0, 0.025]),
               gripper_yaw=0.1, gripper_q=0.3)
    assert est.xy is not None and est._grasp_offset is not None and est.visible is True
    est.reset()
    assert est.xy is None
    assert est.yaw == 0.0
    assert est._grasp_offset is None
    assert est.visible is False


def main() -> int:
    tests = [
        ("E1_ungrasped_visible", test_E1_ungrasped_visible),
        ("E2_ungrasped_invisible", test_E2_ungrasped_invisible),
        ("E3_grasped_visible_clamp", test_E3_grasped_visible_clamp),
        ("E4_grasped_visible_ema_and_yaw_wrap", test_E4_grasped_visible_ema_and_yaw_wrap),
        ("E5_grasped_invisible_offset_init", test_E5_grasped_invisible_offset_init),
        ("E6_grasp_to_ungrasp_empty_close", test_E6_grasp_to_ungrasp_empty_close),
        ("E7_day1_replay", test_E7_day1_replay),
        ("E8_reset", test_E8_reset),
    ]
    failed = 0
    for name, fn in tests:
        try:
            res = fn()
            extra = f" | {res}" if isinstance(res, dict) else ""
            print(f"PASS {name}{extra}")
        except Exception as exc:
            failed += 1
            print(f"FAIL {name}: {type(exc).__name__}: {exc}")
    print(f"SUMMARY: {len(tests) - failed}/{len(tests)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
