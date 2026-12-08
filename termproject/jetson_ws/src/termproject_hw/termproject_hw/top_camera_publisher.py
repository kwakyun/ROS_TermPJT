#!/usr/bin/env python3
"""천장 카메라 → /top_cam (sensor_msgs/Image, bgr8) 퍼블리셔.

7주차 제공 week07_vision_control/top_camera_publisher.py 를 텀프로젝트 전용으로 옮긴 것이다.
- 출력 계약은 원본과 동일: 토픽 /top_cam, encoding bgr8, frame_id top_camera,
  QoS sensor_data, 출력 크기 output_width x output_height (기본 640x480, 늘림 resize).
  → real/config/homography.yaml(image_size 640x480)과 같은 영상 기하를 유지한다.
- 원본 대비 변경: YOLO·cv_bridge 의존 제거(Image 메시지를 직접 구성),
  USB(V4L2) 카메라에 MJPG + 내부 버퍼 1장 고정 적용 (구 docs/21(→ docs/27 §1.2) §2.3 저속 대응).

설정: config/camera.yaml (패키지 share) 또는 --ros-args -p config_path:=<yaml>
개별 덮어쓰기: --ros-args -p device:=/dev/video2 -p publish_hz:=15.0
"""

import array
from pathlib import Path

import cv2
import yaml
from ament_index_python.packages import get_package_share_directory
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image

DEFAULTS = {
    "source": "csi",            # csi | usb | <영상 파일/GStreamer 문자열>
    "device": "/dev/video0",    # usb 일 때 장치 경로 또는 번호
    "sensor_id": 0,             # csi 일 때 센서 번호
    "capture_width": 1920,
    "capture_height": 1080,
    "framerate": 30,
    "fourcc": "MJPG",           # usb 일 때 요청 포맷 (YUYV 는 대역폭 포화로 저속)
    "buffer_size": 1,           # 낡은 프레임 누적 방지
    "output_width": 640,
    "output_height": 480,
    "publish_hz": 20.0,
}


def csi_pipeline(c: dict) -> str:
    return (
        f"nvarguscamerasrc sensor-id={c['sensor_id']} ! "
        "video/x-raw(memory:NVMM), "
        f"width={c['capture_width']}, height={c['capture_height']}, "
        f"framerate={c['framerate']}/1, format=NV12 ! "
        "nvvidconv flip-method=0 ! video/x-raw, format=BGRx ! "
        "videoconvert ! video/x-raw, format=BGR ! "
        "appsink max-buffers=1 drop=true sync=false"
    )


def open_camera(c: dict) -> cv2.VideoCapture:
    source = str(c["source"]).lower()
    if source == "csi":
        cap = cv2.VideoCapture(csi_pipeline(c), cv2.CAP_GSTREAMER)
    elif source == "usb":
        dev = str(c["device"])
        cap = cv2.VideoCapture(int(dev) if dev.isdigit() else dev, cv2.CAP_V4L2)
        if c.get("fourcc"):
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*str(c["fourcc"])))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(c["capture_width"]))
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(c["capture_height"]))
        cap.set(cv2.CAP_PROP_FPS, int(c["framerate"]))
        cap.set(cv2.CAP_PROP_BUFFERSIZE, int(c["buffer_size"]))
    else:
        cap = cv2.VideoCapture(str(c["source"]))
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(
            f"카메라를 열 수 없습니다: source={c['source']} device={c['device']}. "
            "ls /dev/video* 와 다른 프로세스의 장치 점유를 확인하세요."
        )
    return cap


class TopCameraPublisher(Node):
    def __init__(self) -> None:
        super().__init__("top_camera_publisher")
        share = Path(get_package_share_directory("termproject_hw"))
        self.declare_parameter("config_path", str(share / "config" / "camera.yaml"))
        cfg = dict(DEFAULTS)
        path = Path(self.get_parameter("config_path").value)
        if path.is_file():
            cfg.update((yaml.safe_load(path.read_text(encoding="utf-8")) or {}).get("camera", {}))
        # 개별 파라미터 덮어쓰기 (-p device:=/dev/video2 등)
        for key, value in list(cfg.items()):
            self.declare_parameter(key, value)
            cfg[key] = self.get_parameter(key).value
        self._cfg = cfg
        self._size = (int(cfg["output_width"]), int(cfg["output_height"]))
        self._cap = open_camera(cfg)
        self._pub = self.create_publisher(Image, "/top_cam", qos_profile_sensor_data)
        self.create_timer(1.0 / float(cfg["publish_hz"]), self._capture)
        self._fail = 0
        actual = (
            int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            self._cap.get(cv2.CAP_PROP_FPS),
        )
        self.get_logger().info(
            f"Publishing /top_cam {self._size[0]}x{self._size[1]} bgr8 @ {cfg['publish_hz']} Hz "
            f"(source={cfg['source']} device={cfg['device']} capture={actual[0]}x{actual[1]}@{actual[2]:.0f})"
        )

    def _capture(self) -> None:
        ok, frame = self._cap.read()
        if not ok:
            self._fail += 1
            if self._fail % 20 == 1:
                self.get_logger().warning(f"Topcam frame read failed (x{self._fail})")
            return
        self._fail = 0
        if (frame.shape[1], frame.shape[0]) != self._size:
            frame = cv2.resize(frame, self._size, interpolation=cv2.INTER_AREA)
        msg = Image()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = "top_camera"
        msg.height, msg.width = int(frame.shape[0]), int(frame.shape[1])
        msg.encoding = "bgr8"
        msg.is_bigendian = 0
        msg.step = msg.width * 3
        # bytes 를 그대로 대입하면 rclpy 가 원소 92만 개를 Python 루프로 검사해 프레임당 ~170 ms (→ 5 Hz 이하).
        # array('B') 는 검사 없이 복사되는 빠른 경로 (2026-12-07 Jetson 실측).
        msg.data = array.array("B", frame.tobytes())
        self._pub.publish(msg)

    def destroy_node(self):
        self._cap.release()
        return super().destroy_node()


def main(args=None) -> None:
    rclpy.init(args=args)
    node = None
    try:
        node = TopCameraPublisher()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
