"""CubeTrackFilter 및 draw_detection 화이트박스 단위 시험 (D1~D6).

실행: python -m tests.test_detector
"""
from __future__ import annotations

import subprocess
import sys

import cv2
import numpy as np

from real.cube_detector import CubeTrackFilter
from real.vision import CubeDetection, draw_detection, parallax_correct, reproject_parallax


def _make_det(x: float, y: float, yaw: float = 0.1) -> CubeDetection:
    corners = np.array([[100, 100], [160, 100], [160, 160], [100, 160]], dtype=float)
    return CubeDetection(
        xy=np.array([x, y], dtype=float),
        yaw=float(yaw),
        pixel=np.array([130.0, 130.0], dtype=float),
        area_px=3600.0,
        corners_px=corners,
    )


def _base_cfg() -> dict:
    return {
        "workspace_xy": {"x": [0.18, 0.45], "y": [-0.13, 0.13]},
        "xy_offset_m": [0.0, 0.0],
        "smoothing_alpha": 0.6,
        "max_jump_m": 0.03,
        "max_jump_reset_frames": 4,
    }


def test_D1_workspace_reject_preserves_prev() -> None:
    """D1: workspace_xy 밖 검출 차단 및 prev 유지, reject_reason='workspace'."""
    flt = CubeTrackFilter(_base_cfg())
    pose0, reason0 = flt.update(_make_det(0.30, 0.00, 0.2))
    assert pose0 is not None and reason0 is None
    prev_before = flt.prev.copy()

    # 작업판 x/y 경계 밖 검출
    for bad_xy in [(0.10, 0.00), (0.50, 0.00), (0.30, 0.20), (0.30, -0.20)]:
        pose_bad, reason_bad = flt.update(_make_det(*bad_xy, 0.5))
        assert pose_bad is None
        assert reason_bad == "workspace", reason_bad
        assert flt.prev is not None and np.allclose(flt.prev, prev_before)

    # 다음 정상 검출이 기존 prev 와 정상 평활되어야 함
    pose1, reason1 = flt.update(_make_det(0.31, 0.00, 0.25))
    assert reason1 is None and pose1 is not None
    assert abs(pose1[0] - (0.6 * 0.31 + 0.4 * 0.30)) < 1e-9


def test_D2_spike_rejected_then_recovers() -> None:
    """D2: 단일/단기 스파이크(max_jump_m 초과 1~3프레임) 차단 시 prev 유지 → 정상 프레임 즉시 복귀."""
    flt = CubeTrackFilter(_base_cfg())
    pose0, reason0 = flt.update(_make_det(0.30, 0.00, 0.1))
    assert pose0 is not None and reason0 is None
    prev_before = flt.prev.copy()

    # 2프레임 연속 스파이크 (< max_jump_reset_frames=4)
    for k in range(2):
        pose_spk, reason_spk = flt.update(_make_det(0.40, 0.05, -0.3))
        assert pose_spk is None
        assert reason_spk == "jump", reason_spk
        assert flt.jump_streak == k + 1
        assert flt.prev is not None and np.allclose(flt.prev, prev_before)

    # 정상 위치 복귀 시 jump_streak 리셋 & 기존 prev 기준 즉시 평활
    pose_rec, reason_rec = flt.update(_make_det(0.31, 0.00, 0.15))
    assert reason_rec is None and pose_rec is not None
    assert flt.jump_streak == 0
    assert abs(pose_rec[0] - (0.6 * 0.31 + 0.4 * 0.30)) < 1e-9


def test_D3_sustained_jump_resets_and_tracks_new_pose() -> None:
    """D3: 연속 max_jump_reset_frames(4) 이상 새 위치 검출 시 트랙 리셋 후 새 위치 추종.

    설계 선택: N=4번째 연속 점프 프레임에서 prev 리셋과 동시에 새 트랙을 즉시 시작한다.
    """
    flt = CubeTrackFilter(_base_cfg())
    pose0, _ = flt.update(_make_det(0.25, -0.05, 0.0))
    assert pose0 is not None

    # 1~3프레임은 jump 로 거부
    new_pts = [(0.38, 0.06), (0.382, 0.061), (0.379, 0.059)]
    for idx, (nx, ny) in enumerate(new_pts, start=1):
        pose_j, reason_j = flt.update(_make_det(nx, ny, 0.2))
        assert pose_j is None and reason_j == "jump"
        assert flt.jump_streak == idx

    # 4번째 연속 같은 영역 검출: 리셋 후 즉시 새 위치로 수렴 시작
    pose_rst, reason_rst = flt.update(_make_det(0.380, 0.060, 0.25))
    assert reason_rst is None and pose_rst is not None
    assert np.allclose(pose_rst[:2], [0.380, 0.060], atol=1e-9), pose_rst
    assert flt.jump_streak == 0

    # 5번째 프레임: 새 트랙에서 정상 EMA 평활
    pose_next, reason_next = flt.update(_make_det(0.390, 0.060, 0.25))
    assert reason_next is None and pose_next is not None
    assert abs(pose_next[0] - (0.6 * 0.390 + 0.4 * 0.380)) < 1e-9

    # 참고: 산발적 위치(서로 max_jump_m 초과)가 4회 연속 나와도 리셋되지 않아야 함
    flt.reset()
    flt.update(_make_det(0.25, 0.00))
    for sx, sy in [(0.35, 0.05), (0.20, -0.10), (0.42, 0.10), (0.22, 0.08)]:
        p, r = flt.update(_make_det(sx, sy))
        assert p is None and r == "jump"


def test_D4_smoothing_alpha_ema_and_miss_streak() -> None:
    """D4: smoothing_alpha(0.6) 지수 평활 및 miss_streak 리셋 검증."""
    flt = CubeTrackFilter(_base_cfg())
    p0, r0 = flt.update(_make_det(0.30, 0.00, 0.1))
    assert r0 is None and np.allclose(p0[:2], [0.30, 0.00], atol=1e-9)

    p1, r1 = flt.update(_make_det(0.32, -0.02, 0.2))
    assert r1 is None
    assert np.allclose(p1[:2], [0.6 * 0.32 + 0.4 * 0.30, 0.6 * (-0.02)], atol=1e-9)
    assert abs(p1[2] - 0.2) < 1e-9  # yaw 는 평활하지 않음

    # 3프레임 미검출(<4)은 prev 유지, 4번째 미검출에서 prev 리셋
    for k in range(3):
        pm, rm = flt.update(None)
        assert pm is None and rm == "no_det"
        assert flt.miss_streak == k + 1
        assert flt.prev is not None
    pm4, rm4 = flt.update(None)
    assert pm4 is None and rm4 == "no_det"
    assert flt.prev is None


def test_D5_draw_detection_normal_vs_rejected() -> None:
    """D5: vision.draw_detection() 정상(초록) vs 거부(빨강 + REJECTED 텍스트) 검증."""
    blank = np.zeros((240, 640, 3), dtype=np.uint8)
    det = _make_det(0.50, 0.00, 0.2)

    # 1) 정상 검출: 초록 박스 + 초록 텍스트
    img_ok = draw_detection(blank, det)
    assert np.all(blank == 0)  # 원본 불변
    assert tuple(img_ok[100, 130]) == (0, 255, 0), img_ok[100, 130]
    assert img_ok[:40, :250, 1].max() == 255
    assert img_ok[:40, :250, 2].max() == 0

    # 2) 거부 검출: 빨간 박스 + 빨간 REJECTED 텍스트
    img_rej = draw_detection(blank, det, reject_reason="workspace")
    assert tuple(img_rej[100, 130]) == (0, 0, 255), img_rej[100, 130]
    assert img_rej[:, :, 1].max() == 0  # 초록 성분 없음
    assert img_rej[:40, 250:, 2].max() == 255  # REJECTED(workspace): x=... y=... 길게 출력됨

    # 3) 미검출(det=None)
    img_none = draw_detection(blank, None, reject_reason="no_det")
    assert img_none[:, :, 1].max() == 0
    assert img_none[:40, :, 2].max() == 255
    # reject_reason=None 인 하위 호환 호출도 정상 동작
    img_none_compat = draw_detection(blank, None)
    assert img_none_compat[:40, :, 2].max() == 255

    # 텍스트가 640px 이내에 정상 배치되는지 확인
    text = "REJECTED(workspace): x=0.500 y=+0.000"
    (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
    assert 10 + tw < 640, tw


def test_D6_import_without_ros() -> None:
    """D6: ROS(rclpy) 없이 from real.cube_detector import CubeTrackFilter 가능 확인."""
    assert "rclpy" not in sys.modules
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from real.cube_detector import CubeTrackFilter; assert 'rclpy' not in sys.modules",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_D7_reproject_parallax_roundtrip() -> None:
    """D7: reproject_parallax는 parallax_correct의 정확한 역변환이고 동일 높이/0높이에서 항등이다."""
    nadir = [0.327313, 0.040826]
    h_cam = 0.48
    xy_table = np.array([0.405, -0.015], dtype=float)
    xy_h025 = parallax_correct(xy_table, nadir, h_cam, 0.025)
    xy_h120 = parallax_correct(xy_table, nadir, h_cam, 0.120)
    # 0.025m 평면에서 보정된 값을 0.120m -> 0.025m 로 재투영하면 0.120m 평면 값과 일치해야 함
    out_up = reproject_parallax(xy_h120, nadir, h_cam, 0.120, 0.025)
    assert np.allclose(out_up, xy_h025, atol=1e-12)
    out_back = reproject_parallax(out_up, nadir, h_cam, 0.025, 0.120)
    assert np.allclose(out_back, xy_h120, atol=1e-12)
    assert np.allclose(reproject_parallax(xy_h025, nadir, h_cam, 0.025, 0.025), xy_h025, atol=1e-12)
    assert np.allclose(reproject_parallax(xy_h025, nadir, 0.0, 0.025, 0.120), xy_h025, atol=1e-12)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
