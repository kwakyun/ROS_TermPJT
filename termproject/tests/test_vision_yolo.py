"""YOLO 탐지 경로 단위 시험 (docs/28 Y1, 모델·ROS 없이 predictor 주입).

실행: python tests/test_vision_yolo.py
"""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

from real.vision import corners_to_detection, detect_cube_hsv
from real.vision_yolo import (
    UltralyticsObb,
    YoloCubeDetector,
    input_scale_x,
    prepare_input,
    project_corners,
    restore_corners,
    yolo_label_from_corners,
)

ROOT = Path(__file__).resolve().parents[1]
ROI = [150, 60, 460, 420]
HSV_CFG = {"hsv_ranges": [{"low": [3, 100, 110], "high": [15, 255, 255]}], "min_area_px": 100, "max_area_px": 3000,
           "max_aspect_ratio": 1.65, "min_fill_ratio": 0.65, "roi_px": ROI, "cube_top_height_m": 0.025}
# 실물 호모그래피와 비슷한 규모(1 px ≈ 1.25 mm)의 임의 사영 변환
CALIB = {
    "H": np.array([[-1.2e-4, -1.25e-3, 0.62], [-1.25e-3, 1.1e-5, 0.40], [2e-6, 1e-6, 1.0]]),
    "camera_height_m": 0.48,
    "camera_nadir_xy": [0.339, 0.042],
}


def _frame(center=(300.0, 240.0), size=(24.0, 18.0), angle=20.0) -> np.ndarray:
    img = np.full((480, 640, 3), 90, np.uint8)
    box = cv2.boxPoints((center, size, angle))
    cv2.fillPoly(img, [np.round(box).astype(np.int32)], (0, 120, 255))   # 주황 (BGR)
    return img


def _yolo(predictor, **over) -> YoloCubeDetector:
    cfg = {"roi_px": ROI, "unsquash_x": 1.3333, "conf": 0.5, "box_area_px": [100, 3000], "cube_top_height_m": 0.025}
    cfg.update(over)
    return YoloCubeDetector(cfg, predictor=predictor)


def test_Y1_hsv_corners_injected_match_hsv_detection() -> None:
    """HSV 꼭짓점을 YOLO 경로에 주입하면 HSV 탐지와 같은 xy·yaw (unsquash 1 이면 비트 동일)."""
    for k, (c, ang) in enumerate([((300.0, 240.0), 20.0), ((250.5, 180.0), -37.0), ((400.0, 380.0), 44.0)]):
        img = _frame(c, (24.0, 18.0), ang)
        det_h, _ = detect_cube_hsv(img, HSV_CFG, CALIB)
        assert det_h is not None, k
        for ux, atol in ((1.0, 0.0), (1.3333, 1e-12)):
            sx = input_scale_x(ROI, 640, ux)
            corners_in = project_corners(det_h.corners_px, ROI, sx)
            det_y, dbg = _yolo(lambda _img: (corners_in[None], np.array([0.9])), unsquash_x=ux).detect(img, CALIB)
            assert det_y is not None and dbg["reason"] is None, dbg
            assert np.allclose(det_y.xy, det_h.xy, rtol=0, atol=atol), (k, ux, det_y.xy - det_h.xy)
            assert abs(det_y.yaw - det_h.yaw) <= max(atol, 0.0) + 1e-15, (k, ux)
            if ux == 1.0:
                assert np.array_equal(det_y.xy, det_h.xy) and det_y.yaw == det_h.yaw


def test_Y2_preprocess_geometry_roundtrip() -> None:
    """prepare_input 의 실제 영상 변환과 project/restore 좌표 변환이 일치."""
    img = np.zeros((480, 640, 3), np.uint8)
    pts = np.array([[200.0, 100.0], [333.0, 250.0], [450.0, 410.0]])
    for x, y in pts:
        cv2.circle(img, (int(x), int(y)), 3, (255, 255, 255), -1)
    inp = prepare_input(img, ROI, 1.3333)
    sx = input_scale_x(ROI, 640, 1.3333)
    assert inp.shape == (360, int(round(310 * 1.3333)), 3), inp.shape
    proj = project_corners(pts, ROI, sx)
    for (px, py) in proj:
        win = inp[int(py) - 8:int(py) + 9, int(px) - 8:int(px) + 9, 0].astype(float)
        ys, xs = np.mgrid[int(py) - 8:int(py) + 9, int(px) - 8:int(px) + 9]
        cx, cy = (win * xs).sum() / win.sum(), (win * ys).sum() / win.sum()
        assert abs(cx - px) < 0.1 and abs(cy - py) < 0.1, (cx, px, cy, py)
    assert np.allclose(restore_corners(proj, ROI, sx), pts, atol=1e-12)
    assert np.allclose(restore_corners(pts, None, 1.0), pts)


def test_Y3_thresholds_and_selection() -> None:
    """후보 없음 / 신뢰도 미달 / 면적 범위 밖 → 미검출(이유 기록), 여러 후보면 최고 신뢰도."""
    det, dbg = _yolo(lambda _i: (np.zeros((0, 4, 2)), np.zeros(0))).detect(_frame(), CALIB)
    assert det is None and dbg["reason"] == "none" and dbg["n"] == 0

    sq = np.array([[200.0, 150.0], [226.0, 150.0], [226.0, 170.0], [200.0, 170.0]])   # 입력 좌표, 원본 면적 ≈ 390 px
    det, dbg = _yolo(lambda _i: (sq[None], np.array([0.3]))).detect(_frame(), CALIB)
    assert det is None and dbg["reason"] == "low_conf" and abs(dbg["conf"] - 0.3) < 1e-12

    tiny = sq.copy()
    tiny[1:3, 0] = 203.0
    det, dbg = _yolo(lambda _i: (tiny[None], np.array([0.9]))).detect(_frame(), CALIB)
    assert det is None and dbg["reason"] == "area"

    far = sq + [150.0, 150.0]
    det, dbg = _yolo(lambda _i: (np.stack([far, sq]), np.array([0.6, 0.95]))).detect(_frame(), CALIB)
    assert det is not None and dbg["conf"] == 0.95 and dbg["n"] == 2
    sx = input_scale_x(ROI, 640, 1.3333)
    ref = corners_to_detection(restore_corners(sq, ROI, sx), 0.0, 0.025, CALIB)
    assert np.allclose(det.xy, ref.xy)


def test_Y4_label_convention() -> None:
    """라벨 = (OpenCV 픽셀 + 0.5) / 크기, UltralyticsObb 출력 −0.5 와 짝."""
    c = np.array([[0.0, 0.0], [99.0, 0.0], [99.0, 49.0], [0.0, 49.0]])
    line = yolo_label_from_corners(c, 100, 50)
    vals = [float(v) for v in line.split()]
    assert vals[0] == 0 and len(vals) == 9
    n = np.array(vals[1:]).reshape(4, 2)
    assert np.allclose(n * [100, 50] - 0.5, c)
    assert np.allclose(n[2], [0.995, 0.99])


def test_Y5_runtime_path_has_no_hsv() -> None:
    """G1: 실행 경로(cube_detector)는 HSV 탐지를 부르지 않고, real.yaml detector 최상위에 HSV 키가 없다."""
    src = (ROOT / "real" / "cube_detector.py").read_text(encoding="utf-8")
    for bad in ("detect_cube_hsv", "color_mask", "hsv_ranges", "inRange", "findContours"):
        assert bad not in src, bad
    assert re.search(r"YoloCubeDetector\(self\.det_cfg\)", src)
    det = yaml.safe_load((ROOT / "real" / "config" / "real.yaml").read_text(encoding="utf-8"))["detector"]
    for k in ("hsv_ranges", "min_area_px", "max_aspect_ratio", "min_fill_ratio"):
        assert k not in det, k
    for k in ("model", "imgsz", "conf", "iou", "unsquash_x", "roi_px", "cube_top_height_m"):
        assert k in det, k
    assert "hsv_ranges" in det["label_assist"]


def test_Y6_imports_stay_light() -> None:
    """ROS·ultralytics 없이 cube_detector·vision_yolo import 가능 (ultralytics 는 모델 생성 때만)."""
    code = ("import sys; import real.cube_detector, real.vision_yolo; "
            "assert 'rclpy' not in sys.modules and 'ultralytics' not in sys.modules")
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=ROOT, check=False)
    assert proc.returncode == 0, proc.stderr


def test_Y7_missing_model_fails_loudly() -> None:
    """가중치가 없으면 대체 경로 없이 즉시 오류."""
    try:
        UltralyticsObb("real/models/__missing__.pt", 416, 0.1, 0.5)
    except FileNotFoundError as e:
        assert "__missing__" in str(e)
    else:
        raise AssertionError("FileNotFoundError 기대")


def test_Y8_ultralytics_interface_if_available() -> None:
    """(ultralytics·yolov8n-obb.pt 가 있으면) 실제 래퍼 출력 형식 확인."""
    w = ROOT / "real" / "models" / "yolov8n-obb.pt"
    try:
        import ultralytics  # noqa: F401
    except ImportError:
        print("  skip: ultralytics 없음")
        return
    if not w.exists():
        print("  skip: yolov8n-obb.pt 없음")
        return
    pred = UltralyticsObb(str(w), 416, 0.01, 0.5)
    corners, conf = pred(prepare_input(_frame(), ROI, 1.3333))
    assert corners.ndim == 3 and corners.shape[1:] == (4, 2) and conf.shape == (len(corners),)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
