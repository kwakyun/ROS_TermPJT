"""ROS 2 노드: /top_cam 이미지 → YOLOv8-OBB 탐지 → 큐브 base_link (x, y, yaw) → /cube_obs

탐지는 YOLO 하나다(vision_yolo.YoloCubeDetector, docs/28). HSV 대체 경로는 두지 않는다(조교 공지 12/09).

실행(PC, ROS 2 Humble + venv):  python3 real/cube_detector.py [--config real/config/real.yaml]
발행: /cube_obs  std_msgs/Float64MultiArray  data = [x, y, yaw, valid(0/1), stamp_sec]
      /cube_debug sensor_msgs/Image  검출 결과 그림 (rqt_image_view 로 확인)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import yaml

try:
    from .vision import CubeDetection, draw_detection, load_homography
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from vision import CubeDetection, draw_detection, load_homography  # noqa: E402


class CubeTrackFilter:
    """ROS 비의존 큐브 검출 시계열 필터 (작업판 경계, 연속 점프 리셋, EMA 평활).

    설계 선택:
    - workspace_xy 밖 검출: self.prev 를 유지하고 (None, "workspace") 를 반환한다.
      연속 점프 카운터(jump_streak)는 끊긴 것으로 보아 0으로 초기화한다.
    - max_jump_m 초과: jump_streak 를 증가시킨다(직전 점프 영역과 max_jump_m 이내일 때 누적,
      다른 영역으로 다시 튀면 1부터 재계산). jump_streak < max_jump_reset_frames 이면
      self.prev 를 유지하고 (None, "jump") 를 반환한다.
    - 연속 jump_streak >= max_jump_reset_frames 프레임 동안 같은 새 영역 검출이 유지되면
      실제 큐브 이동으로 판단하여 self.prev = None, jump_streak = 0 으로 리셋하고
      해당 프레임(N번째)에서 즉시 새 트랙을 시작한다.
    - det is None: miss_streak += 1, miss_streak >= max_jump_reset_frames 이면
      self.prev = None 으로 리셋하고 (None, "no_det") 를 반환한다.
    """

    def __init__(self, det_cfg: dict) -> None:
        self.workspace_xy = det_cfg.get("workspace_xy")
        self.xy_off = np.asarray(det_cfg.get("xy_offset_m", [0.0, 0.0]), dtype=float)
        self.smoothing_alpha = float(det_cfg.get("smoothing_alpha", 0.6))
        raw_mj = det_cfg.get("max_jump_m", 0.03)
        self.max_jump_m = None if raw_mj is None else float(raw_mj)
        self.max_jump_reset_frames = max(1, int(det_cfg.get("max_jump_reset_frames", 4)))
        self.reset()

    def reset(self) -> None:
        """내부 추적 상태를 초기화한다."""
        self.prev: Optional[np.ndarray] = None
        self.jump_streak: int = 0
        self.miss_streak: int = 0
        self._jump_anchor: Optional[np.ndarray] = None

    def update(
        self, det: Optional[CubeDetection]
    ) -> tuple[Optional[tuple[float, float, float]], Optional[str]]:
        """단일 검출 결과를 필터링해 ((x, y, yaw), None) 또는 (None, reject_reason) 을 반환한다."""
        if det is None:
            self.miss_streak += 1
            self.jump_streak = 0
            self._jump_anchor = None
            if self.miss_streak >= self.max_jump_reset_frames:
                self.prev = None
            return None, "no_det"

        xy_raw = np.asarray(det.xy, dtype=float)[:2] + self.xy_off
        ws = self.workspace_xy
        if ws is not None:
            x_lo, x_hi = ws["x"]
            y_lo, y_hi = ws["y"]
            if not (x_lo <= xy_raw[0] <= x_hi and y_lo <= xy_raw[1] <= y_hi):
                self.jump_streak = 0
                self._jump_anchor = None
                return None, "workspace"

        if self.prev is not None and self.max_jump_m is not None:
            if float(np.linalg.norm(xy_raw - self.prev[:2])) > self.max_jump_m:
                if (
                    self._jump_anchor is not None
                    and float(np.linalg.norm(xy_raw - self._jump_anchor)) <= self.max_jump_m
                ):
                    self.jump_streak += 1
                else:
                    self.jump_streak = 1
                self._jump_anchor = xy_raw.copy()
                if self.jump_streak < self.max_jump_reset_frames:
                    return None, "jump"
                self.prev = None
                self.jump_streak = 0
                self._jump_anchor = None

        self.jump_streak = 0
        self.miss_streak = 0
        self._jump_anchor = None
        a = self.smoothing_alpha
        if self.prev is None or a >= 1.0:
            xy = xy_raw
        else:
            xy = a * xy_raw + (1.0 - a) * self.prev[:2]
        yaw = float(det.yaw)  # yaw 는 ±45° 경계 때문에 평활하지 않음
        self.prev = np.array([xy[0], xy[1], yaw], dtype=float)
        return (float(xy[0]), float(xy[1]), yaw), None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="real/config/real.yaml")
    ap.add_argument("--model", default=None, help="detector.model 덮어쓰기 (예: real/models/cube_obb_sim.pt)")
    ap.add_argument("--conf", type=float, default=None, help="detector.conf 덮어쓰기")
    args, ros_args = ap.parse_known_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    if args.model:
        cfg["detector"]["model"] = args.model
    if args.conf is not None:
        cfg["detector"]["conf"] = args.conf
    import rclpy
    from cv_bridge import CvBridge
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Image
    from std_msgs.msg import Float64MultiArray

    class CubeDetector(Node):
        def __init__(self) -> None:
            super().__init__("cube_detector")
            self.det_cfg = cfg["detector"]
            self.calib = load_homography(self.det_cfg["homography"])
            try:
                from .vision_yolo import YoloCubeDetector
            except ImportError:
                from vision_yolo import YoloCubeDetector
            self.detector = YoloCubeDetector(self.det_cfg)
            self.track_filter = CubeTrackFilter(self.det_cfg)
            self.bridge = CvBridge()
            self.pub = self.create_publisher(Float64MultiArray, cfg["ros"]["cube_topic"], 10)
            self.dbg = self.create_publisher(Image, cfg["ros"]["debug_image_topic"], 2)
            self.create_subscription(Image, cfg["ros"]["image_topic"], self.on_image, qos_profile_sensor_data)
            self.n = self.miss = 0
            self.infer_ms: list[float] = []
            self.get_logger().info(f"cube_detector: {cfg['ros']['image_topic']} -> {cfg['ros']['cube_topic']}")

        def on_image(self, msg: Image) -> None:
            img = self.bridge.imgmsg_to_cv2(msg, "bgr8")
            det_raw, dbg = self.detector.detect(img, self.calib)
            self.infer_ms.append(dbg["infer_ms"])
            stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
            out = Float64MultiArray()
            self.n += 1
            pose, reason = self.track_filter.update(det_raw)
            if pose is not None:
                x, y, yaw = pose
                out.data = [x, y, yaw, 1.0, stamp]
            else:
                self.miss += 1
                out.data = [0.0, 0.0, 0.0, 0.0, stamp]
            self.pub.publish(out)
            if self.n % 2 == 0:
                self.dbg.publish(
                    self.bridge.cv2_to_imgmsg(
                        draw_detection(img, det_raw, reject_reason=reason or dbg["reason"], conf=dbg["conf"]), "bgr8"
                    )
                )
            if self.n % 200 == 0:
                ms = np.asarray(self.infer_ms[-200:])
                self.get_logger().info(
                    f"detection rate {(1 - self.miss / self.n) * 100:.1f}%  "
                    f"infer p50 {np.percentile(ms, 50):.1f} ms  p95 {np.percentile(ms, 95):.1f} ms"
                )
                self.infer_ms = self.infer_ms[-200:]

    rclpy.init(args=ros_args)
    node = CubeDetector()
    from rclpy.executors import ExternalShutdownException

    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
