"""큐브 탐지: YOLOv8n-OBB (실행 경로 탐지기, docs/37 참조). ROS 비의존.

흐름:  BGR 640x480 ─[전처리, OpenCV] ROI 자르기 → 가로 배율(비등방 축소 되돌림)
                 ─[탐지, YOLO-OBB] 회전 박스 4꼭짓점 + 신뢰도
                 ─[후처리] 원본 픽셀 좌표 복원 → vision.corners_to_detection (호모그래피·시차·yaw 접기)

- ultralytics 는 이 파일에서만 import 한다(지연 import). 시험은 predictor 주입으로 모델 없이 돌린다.
- `prepare_input` / `restore_corners` 는 학습 데이터 생성기·라벨 도구도 같이 쓴다(전처리 단일 출처).
- 신뢰도 임계값 미만·면적 범위 밖은 미검출로 내보낸다. 가림 처리는 추적 필터·추정기가 맡는다(G5: 틀린 위치보다 놓침).
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Callable, Optional

import cv2
import numpy as np

try:
    from .vision import CubeDetection, corners_to_detection
except ImportError:
    from vision import CubeDetection, corners_to_detection  # noqa: E402

TERMPROJECT = Path(__file__).resolve().parents[1]

# predictor(img_bgr) -> (corners (N,4,2) 입력 이미지 픽셀, conf (N,))
Predictor = Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]]


def prepare_input(bgr: np.ndarray, roi_px: Optional[list], unsquash_x: float) -> np.ndarray:
    """원본 프레임 → 모델 입력. ROI [x0, y0, x1, y1] 자르기 후 가로만 unsquash_x 배 (INTER_LINEAR)."""
    img = bgr
    if roi_px:
        x0, y0, x1, y1 = (int(v) for v in roi_px)
        img = img[y0:y1, x0:x1]
    if abs(unsquash_x - 1.0) > 1e-9:
        h, w = img.shape[:2]
        img = cv2.resize(img, (int(round(w * unsquash_x)), h), interpolation=cv2.INTER_LINEAR)
    return np.ascontiguousarray(img)


def input_scale_x(roi_px: Optional[list], frame_w: int, unsquash_x: float) -> float:
    """prepare_input 이 실제로 쓴 가로 배율 (정수 반올림 반영)."""
    w = (int(roi_px[2]) - int(roi_px[0])) if roi_px else frame_w
    return int(round(w * unsquash_x)) / w


def restore_corners(corners_in: np.ndarray, roi_px: Optional[list], sx: float) -> np.ndarray:
    """모델 입력 픽셀 → 원본 프레임 픽셀 (prepare_input 의 역변환). cv2.resize 픽셀 중심 규약을 따른다."""
    c = np.asarray(corners_in, dtype=np.float64).copy()
    if abs(sx - 1.0) > 1e-12:
        c[..., 0] = (c[..., 0] + 0.5) / sx - 0.5
    if roi_px:
        c[..., 0] += float(roi_px[0])
        c[..., 1] += float(roi_px[1])
    return c


def project_corners(corners_px: np.ndarray, roi_px: Optional[list], sx: float) -> np.ndarray:
    """원본 프레임 픽셀 → 모델 입력 픽셀 (restore_corners 의 역). 라벨 생성용."""
    c = np.asarray(corners_px, dtype=np.float64).copy()
    if roi_px:
        c[..., 0] -= float(roi_px[0])
        c[..., 1] -= float(roi_px[1])
    if abs(sx - 1.0) > 1e-12:
        c[..., 0] = (c[..., 0] + 0.5) * sx - 0.5
    return c


def yolo_label_from_corners(corners_in: np.ndarray, in_w: int, in_h: int, cls: int = 0) -> str:
    """모델 입력 픽셀(OpenCV 규약) 4꼭짓점 → YOLO-OBB 라벨 한 줄 'cls x1 y1 ... x4 y4' (0~1 정규화)."""
    c = np.asarray(corners_in, dtype=np.float64).reshape(4, 2)
    n = np.column_stack([(c[:, 0] + 0.5) / in_w, (c[:, 1] + 0.5) / in_h])
    n = np.clip(n, 0.0, 1.0)
    return " ".join([str(cls)] + [f"{v:.6f}" for v in n.reshape(-1)])


class UltralyticsObb:
    """ultralytics YOLO-OBB 래퍼 → Predictor."""

    def __init__(self, model_path: str, imgsz: int, conf: float, iou: float, device: str = "cpu",
                 threads: Optional[int] = None) -> None:
        p = Path(model_path)
        if not p.is_absolute():
            p = TERMPROJECT / p
        if not p.exists():
            raise FileNotFoundError(f"YOLO 가중치 없음: {p} (real/models/README.md)")
        if threads:
            import torch
            torch.set_num_threads(int(threads))
        from ultralytics import YOLO

        self.model = YOLO(str(p), task="obb")
        self.kw = dict(imgsz=int(imgsz), conf=float(conf), iou=float(iou), device=device, verbose=False, max_det=5)

    def __call__(self, img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        r = self.model.predict(img, **self.kw)[0]
        if r.obb is None or len(r.obb) == 0:
            return np.zeros((0, 4, 2)), np.zeros(0)
        # ultralytics 는 연속 좌표(픽셀 가장자리 = 0), 이 모듈·호모그래피는 OpenCV 규약(픽셀 중심 = 정수) → −0.5.
        # 라벨 쓰기는 반대로 +0.5 (yolo_label_from_corners). 섞으면 약 0.5 px(≈0.6 mm) 편향.
        corners = r.obb.xyxyxyxy.cpu().numpy().astype(np.float64) - 0.5
        return corners, r.obb.conf.cpu().numpy().astype(np.float64)


class YoloCubeDetector:
    """detect(bgr, calib) -> (CubeDetection | None, debug dict). debug: conf, n, reason, infer_ms."""

    def __init__(self, cfg: dict, predictor: Optional[Predictor] = None) -> None:
        self.roi = cfg.get("roi_px")
        self.unsquash_x = float(cfg.get("unsquash_x", 1.0))
        self.conf = float(cfg.get("conf", 0.5))
        self.box_area_px = cfg.get("box_area_px")
        self.cube_h = float(cfg["cube_top_height_m"])
        if predictor is None:
            # 후보는 conf 보다 낮은 값까지 받아 디버그에 최고 신뢰도를 보이되, 채택은 self.conf 로 판정한다.
            predictor = UltralyticsObb(cfg["model"], cfg.get("imgsz", 384), min(self.conf, 0.1),
                                       cfg.get("iou", 0.5), cfg.get("device", "cpu"), cfg.get("threads"))
        self.predictor = predictor

    def detect(self, bgr: np.ndarray, calib: dict) -> tuple[Optional[CubeDetection], dict]:
        inp = prepare_input(bgr, self.roi, self.unsquash_x)
        sx = input_scale_x(self.roi, bgr.shape[1], self.unsquash_x)
        t0 = time.perf_counter()
        corners_in, conf = self.predictor(inp)
        dbg: dict = {"infer_ms": (time.perf_counter() - t0) * 1e3, "n": int(len(conf)), "conf": None, "reason": None}
        if len(conf) == 0:
            dbg["reason"] = "none"
            return None, dbg
        k = int(np.argmax(conf))
        dbg["conf"] = float(conf[k])
        if conf[k] < self.conf:
            dbg["reason"] = "low_conf"
            return None, dbg
        corners_px = restore_corners(corners_in[k], self.roi, sx)
        area = float(cv2.contourArea(corners_px.astype(np.float32)))
        if self.box_area_px is not None and not (self.box_area_px[0] <= area <= self.box_area_px[1]):
            dbg["reason"] = "area"
            return None, dbg
        return corners_to_detection(corners_px, area, self.cube_h, calib), dbg
