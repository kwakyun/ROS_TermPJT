"""실물 관측: 큐브 4꼭짓점 픽셀 → base_link 좌표 (ROS 비의존 순수 함수).

탐지(꼭짓점 얻기)와 좌표 변환을 나눈다 (docs/28 §2).
- 좌표 변환 `corners_to_detection` (탐지기 공용, 단일 출처):
  - 호모그래피 H: 작업판 평면의 픽셀 → base_link XY (체커 꼭짓점·빨간 기준점으로 보정)
  - 시차 보정: 카메라는 큐브 '윗면'(작업판 위 25 mm)을 보므로 평면 호모그래피 결과가
    카메라 바로 아래점(nadir)에서 바깥으로 밀려 보인다 → (1 - h/H_cam) 비율로 당겨 준다.
  - yaw: 변환된 꼭짓점으로 변 방향을 구해 [-45°, 45°)로 접음 (큐브 90° 대칭 → 원래 모호성 없음)
- 실행 경로 탐지기: `vision_yolo.YoloCubeDetector` (YOLOv8-OBB). 조교 공지(12/09): 초기 탐지를 OpenCV 만으로 하면 안 된다.
- `detect_cube_hsv` (HSV 색 분할 → minAreaRect): **오프라인 분석·라벨 초안·HSV Before 비교 전용.**
  실행 경로(`cube_detector`)에서 호출하지 않는다(tests/test_vision_yolo.py 가 검사).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np
import yaml


@dataclass
class CubeDetection:
    xy: np.ndarray          # base_link [m]
    yaw: float              # [-π/4, π/4)
    pixel: np.ndarray       # 중심 픽셀
    area_px: float
    corners_px: np.ndarray  # 4x2


def load_homography(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        d = yaml.safe_load(f)
    d["H"] = np.asarray(d["H"], dtype=float)
    return d


def pixels_to_base(H: np.ndarray, px: np.ndarray) -> np.ndarray:
    pts = np.asarray(px, dtype=np.float64).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(pts, H).reshape(-1, 2)


def parallax_correct(xy: np.ndarray, nadir_xy, cam_height: float, point_height: float) -> np.ndarray:
    k = 1.0 - point_height / cam_height
    nadir = np.asarray(nadir_xy, dtype=float)
    return nadir + (np.asarray(xy) - nadir) * k


def reproject_parallax(
    xy: np.ndarray,
    nadir_xy,
    cam_height: float,
    from_height: float,
    to_height: float,
) -> np.ndarray:
    """Reproject a parallax-corrected 2D point from `from_height` to `to_height`."""
    arr = np.asarray(xy, dtype=float)
    if cam_height <= 0.0:
        return arr.copy()
    denom = 1.0 - float(from_height) / float(cam_height)
    if abs(denom) < 1e-6:
        return arr.copy()
    nadir = np.asarray(nadir_xy, dtype=float)
    scale = (1.0 - float(to_height) / float(cam_height)) / denom
    return nadir + (arr - nadir) * scale


def color_mask(bgr: np.ndarray, hsv_ranges: list) -> np.ndarray:
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    mask = np.zeros(hsv.shape[:2], np.uint8)
    for r in hsv_ranges:
        mask |= cv2.inRange(hsv, np.array(r["low"], np.uint8), np.array(r["high"], np.uint8))
    k = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k, iterations=2)
    return mask


def corners_to_detection(
    corners_px: np.ndarray,
    area_px: float,
    cube_top_height_m: float,
    calib: dict,
    pixel: Optional[np.ndarray] = None,
) -> CubeDetection:
    """큐브 윗면 4꼭짓점 픽셀(원본 640x480 좌표, 둘레 순서) → CubeDetection.

    pixel 이 없으면 꼭짓점 평균을 중심 픽셀로 쓴다.
    """
    corners_px = np.asarray(corners_px)
    corners = pixels_to_base(calib["H"], corners_px)
    h_cam = float(calib.get("camera_height_m", 0.0))
    if h_cam > 0:
        corners = parallax_correct(corners, calib["camera_nadir_xy"], h_cam, float(cube_top_height_m))
    center = corners.mean(axis=0)
    edge = corners[1] - corners[0]
    yaw = float(np.arctan2(edge[1], edge[0]))
    yaw = float((yaw + np.pi / 4) % (np.pi / 2) - np.pi / 4)
    if pixel is None:
        pixel = np.asarray(corners_px, dtype=np.float64).mean(axis=0)
    return CubeDetection(center, yaw, np.asarray(pixel), float(area_px), corners_px)


def detect_cube_hsv(bgr: np.ndarray, cfg: dict, calib: dict) -> tuple[Optional[CubeDetection], np.ndarray]:
    """HSV 색 분할 탐지. 오프라인 분석·라벨 초안 전용 (실행 경로 금지, 모듈 docstring 참고)."""
    mask = color_mask(bgr, cfg["hsv_ranges"])
    roi = cfg.get("roi_px")                       # [x0, y0, x1, y1] 작업판 바깥 오검출 제거
    if roi:
        m2 = np.zeros_like(mask)
        m2[roi[1]:roi[3], roi[0]:roi[2]] = mask[roi[1]:roi[3], roi[0]:roi[2]]
        mask = m2
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    max_aspect = cfg.get("max_aspect_ratio")
    min_fill = cfg.get("min_fill_ratio")
    valid = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if not (cfg["min_area_px"] <= area <= cfg["max_area_px"]):
            continue
        if max_aspect is not None or min_fill is not None:
            w, h = cv2.minAreaRect(cnt)[1]
            if min(w, h) <= 1e-6:
                continue
            if max_aspect is not None and max(w, h) / min(w, h) > float(max_aspect):
                continue
            if min_fill is not None and (area / (w * h)) < float(min_fill):
                continue
        valid.append(cnt)
    if not valid:
        return None, mask
    c = max(valid, key=cv2.contourArea)
    rect = cv2.minAreaRect(c)
    det = corners_to_detection(
        cv2.boxPoints(rect), cv2.contourArea(c), cfg["cube_top_height_m"], calib, pixel=np.asarray(rect[0])
    )
    return det, mask


def draw_detection(
    bgr: np.ndarray,
    det: Optional[CubeDetection],
    reject_reason: Optional[str] = None,
    conf: Optional[float] = None,
) -> np.ndarray:
    out = bgr.copy()
    if conf is not None:
        cv2.putText(out, f"conf={conf:.2f}", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 2)
    if det is None:
        msg = "no cube" if not reject_reason else f"no cube ({reject_reason})"
        cv2.putText(out, msg, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        return out
    if reject_reason is not None:
        color = (0, 0, 255)
        text = f"REJECTED({reject_reason}): x={det.xy[0]:.3f} y={det.xy[1]:+.3f}"
        scale = 0.55
    else:
        color = (0, 255, 0)
        text = f"x={det.xy[0]:.3f} y={det.xy[1]:+.3f} yaw={np.degrees(det.yaw):+.1f}"
        scale = 0.6
    cv2.polylines(out, [det.corners_px.astype(int)], True, color, 2)
    cv2.circle(out, tuple(det.pixel.astype(int)), 3, (0, 0, 255), -1)
    cv2.putText(out, text, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2)
    return out
