"""YOLO 학습·검증용 실물 프레임 수집 (docs/28 Y3, 절차 docs/25 §8).

/top_cam 프레임을 PNG(무손실)로 저장하고, 같은 시각의 /real/joint_states 와 /cube_obs(현행 탐지 결과)를
index.csv 한 줄에 함께 남긴다. 저장한 원본 프레임은 나중에 라벨(YOLO-OBB)·HSV Before 비교·가림 분석에 쓴다.

실행 (PC, pc_env.sh 후 termproject/):
  python3 real/lab/capture_frames.py --tag empty                 # 기본 4 Hz 저장, 키 입력으로 태그 변경
  python3 real/lab/capture_frames.py --tag occl --hz 8 --sec 120
  python3 real/lab/capture_frames.py --selftest                  # ROS 없이 저장 형식 자체 시험
  python3 real/lab/capture_frames.py fake-pub                    # 리허설용 가짜 /top_cam·/real/joint_states 발행

실행 중 키 입력 (한 줄 입력 후 Enter):
  <태그>   이후 프레임의 태그를 바꾼다 (예: grid_x300_y000_yaw0, goal, occl, empty, distract)
  p        일시정지/재개 (큐브를 옮기는 동안 손이 찍히지 않게)
  s        1장 즉시 저장 (일시정지 중에도)
  q        종료

저장 위치: logs/yolo/real/<YYYYmmdd>/<session>/frames/<session>_<NNNNN>.png + index.csv + meta.yaml
- PNG 는 /top_cam 그대로(640x480, Jetson 이 1920x1080 을 비등방 축소한 영상)다. 자르기·크기 변환은 학습 단계에서 한다.
- spin_once 큐 적체(12/09 계단 도구 결함)를 피하려고 고정 sleep 없이 콜백을 계속 처리한다.
"""
from __future__ import annotations

import argparse
import array
import csv
import math
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

JOINT_NAMES = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
INDEX_COLUMNS = (
    ["file", "tag", "img_stamp", "recv_wall", "js_stamp", "js_age_s"]
    + [f"q_{n}" for n in JOINT_NAMES]
    + ["obs_x", "obs_y", "obs_yaw", "obs_valid", "obs_stamp", "obs_age_s"]
)


# ---------------------------------------------------------------- ROS 비의존 순수 함수

def image_from_fields(data: bytes, height: int, width: int, step: int, encoding: str) -> np.ndarray:
    """sensor_msgs/Image 필드 → BGR uint8 (cv_bridge 비의존). bgr8·rgb8·mono8 지원."""
    buf = np.frombuffer(bytes(data), dtype=np.uint8)
    enc = encoding.lower()
    ch = {"bgr8": 3, "rgb8": 3, "mono8": 1}.get(enc)
    if ch is None:
        raise ValueError(f"지원하지 않는 encoding: {encoding}")
    rows = buf[: height * step].reshape(height, step)[:, : width * ch]
    img = rows.reshape(height, width, ch) if ch == 3 else rows.reshape(height, width)
    if enc == "rgb8":
        img = img[:, :, ::-1]
    elif enc == "mono8":
        img = np.repeat(img[:, :, None], 3, axis=2)
    return np.ascontiguousarray(img)


class RateGate:
    """이미지 stamp 기준 저장 간격 제한 (hz <= 0 이면 모든 프레임 저장)."""

    def __init__(self, hz: float) -> None:
        self.period = 0.0 if hz <= 0 else 1.0 / hz
        self.last: Optional[float] = None

    def ready(self, stamp: float) -> bool:
        if self.last is not None and stamp < self.last:      # 시계 되감김(발행자 재시작) → 다시 시작
            self.last = None
        if self.last is None or stamp - self.last >= self.period - 1e-6:
            self.last = stamp
            return True
        return False


@dataclass
class Latest:
    """마지막으로 받은 관절·탐지 값 (stamp 는 header 시각, PC 시계 기준 아님)."""
    js_stamp: float = math.nan
    q: tuple = field(default_factory=lambda: (math.nan,) * len(JOINT_NAMES))
    obs: tuple = (math.nan, math.nan, math.nan, math.nan, math.nan)   # x, y, yaw, valid, stamp


def joint_vector(names: Sequence[str], positions: Sequence[float]) -> tuple:
    """JointState 의 이름 순서와 상관없이 JOINT_NAMES 순서로 정렬 (없는 관절은 nan)."""
    m = dict(zip(names, positions))
    return tuple(float(m.get(n, math.nan)) for n in JOINT_NAMES)


def index_row(file: str, tag: str, img_stamp: float, recv_wall: float, lat: Latest) -> list:
    js_age = img_stamp - lat.js_stamp if not math.isnan(lat.js_stamp) else math.nan
    obs_age = img_stamp - lat.obs[4] if not math.isnan(lat.obs[4]) else math.nan
    return (
        [file, tag, f"{img_stamp:.6f}", f"{recv_wall:.6f}", f"{lat.js_stamp:.6f}", f"{js_age:.4f}"]
        + [f"{v:.5f}" for v in lat.q]
        + [f"{lat.obs[0]:.5f}", f"{lat.obs[1]:.5f}", f"{lat.obs[2]:.5f}", f"{lat.obs[3]:.0f}" if not math.isnan(lat.obs[3]) else "nan",
           f"{lat.obs[4]:.6f}", f"{obs_age:.4f}"]
    )


class FrameStore:
    """PNG + index.csv 기록기. 같은 세션 폴더에 다시 열면 이어서 쓴다(번호 이어감)."""

    def __init__(self, root: Path, session: str) -> None:
        import cv2  # noqa: F401  (임포트 실패를 시작 시점에 드러냄)

        self.dir = root / session
        self.frames = self.dir / "frames"
        self.frames.mkdir(parents=True, exist_ok=True)
        self.session = session
        self.index_path = self.dir / "index.csv"
        new = not self.index_path.exists()
        self._fh = open(self.index_path, "a", newline="", encoding="utf-8")
        self._w = csv.writer(self._fh)
        if new:
            self._w.writerow(INDEX_COLUMNS)
        existing = sorted(self.frames.glob(f"{session}_*.png"))
        self.n = int(existing[-1].stem.rsplit("_", 1)[1]) + 1 if existing else 0
        self.per_tag: dict[str, int] = {}
        self._lock = threading.Lock()

    def save(self, bgr: np.ndarray, tag: str, img_stamp: float, recv_wall: float, lat: Latest) -> str:
        import cv2

        with self._lock:
            name = f"{self.session}_{self.n:05d}.png"
            if not cv2.imwrite(str(self.frames / name), bgr):
                raise IOError(f"PNG 저장 실패: {name}")
            self._w.writerow(index_row(f"frames/{name}", tag, img_stamp, recv_wall, lat))
            self._fh.flush()
            self.n += 1
            self.per_tag[tag] = self.per_tag.get(tag, 0) + 1
            return name

    def close(self) -> None:
        self._fh.close()


def write_meta(path: Path, args: argparse.Namespace, topics: dict) -> None:
    import yaml

    meta = {
        "created_wall": time.strftime("%Y-%m-%d %H:%M:%S"),
        "topics": topics,
        "save_hz": args.hz,
        "image_note": "/top_cam 원본 640x480 (1920x1080 비등방 축소). 자르기·리사이즈 없음",
        "index_columns": INDEX_COLUMNS,
    }
    path.write_text(yaml.safe_dump(meta, allow_unicode=True, sort_keys=False), encoding="utf-8")


def handle_command(line: str, state: dict) -> Optional[str]:
    """키 입력 1줄 해석. state 키: tag, paused, quit, snap. 반환: 화면 출력 문구."""
    cmd = line.strip()
    if not cmd:
        return None
    if cmd == "q":
        state["quit"] = True
        return "종료"
    if cmd == "p":
        state["paused"] = not state["paused"]
        return "일시정지" if state["paused"] else "재개"
    if cmd == "s":
        state["snap"] = True
        return "1장 저장"
    if any(c in cmd for c in " /\\,"):
        return f"태그에 공백·/·\\·, 사용 불가: {cmd!r}"
    state["tag"] = cmd
    return f"태그 = {cmd}"


# ---------------------------------------------------------------- 자체 시험 (ROS 없음)

def selftest() -> None:
    import tempfile

    import cv2

    # 1) 인코딩 변환 (패딩된 step 포함)
    rng = np.random.default_rng(0)
    bgr = rng.integers(0, 256, (6, 5, 3), dtype=np.uint8)
    step = 5 * 3 + 4
    padded = np.zeros((6, step), np.uint8)
    padded[:, :15] = bgr.reshape(6, 15)
    assert np.array_equal(image_from_fields(padded.tobytes(), 6, 5, step, "bgr8"), bgr)
    rgb = np.ascontiguousarray(bgr[:, :, ::-1])
    assert np.array_equal(image_from_fields(rgb.tobytes(), 6, 5, 15, "rgb8"), bgr)
    mono = bgr[:, :, 0].copy()
    assert image_from_fields(mono.tobytes(), 6, 5, 5, "mono8").shape == (6, 5, 3)

    # 2) 저장 간격 (20 Hz 입력, 4 Hz 저장 → 5프레임마다 1장, 되감김 시 재시작)
    g = RateGate(4.0)
    kept = [k for k in range(40) if g.ready(100.0 + k * 0.05)]
    assert kept == list(range(0, 40, 5)), kept
    assert g.ready(50.0)
    assert all(RateGate(0).ready(1.0 + k * 1e-3) for k in range(5))

    # 3) 관절 이름 순서 정렬
    q = joint_vector(["gripper", "shoulder_pan", "elbow_flex"], [0.6, 0.1, -0.2])
    assert q[0] == 0.1 and q[2] == -0.2 and q[5] == 0.6 and math.isnan(q[1])

    # 4) 저장·이어쓰기·CSV 형식·PNG 무손실
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        lat = Latest(js_stamp=10.00, q=(0.0, 1.0, -1.0, 0.5, 0.0, 0.6), obs=(0.30, 0.0, 0.1, 1.0, 10.02))
        img = rng.integers(0, 256, (480, 640, 3), dtype=np.uint8)
        st = FrameStore(root, "s1")
        st.save(img, "empty", 10.05, 1234.5, lat)
        st.save(img, "occl", 10.30, 1234.8, Latest())
        st.close()
        st2 = FrameStore(root, "s1")                     # 같은 세션 이어쓰기
        name = st2.save(img, "occl", 10.55, 1235.0, lat)
        st2.close()
        assert name == "s1_00002.png", name
        back = cv2.imread(str(root / "s1" / "frames" / name))
        assert np.array_equal(back, img)
        rows = list(csv.DictReader(open(root / "s1" / "index.csv", encoding="utf-8")))
        assert list(rows[0].keys()) == INDEX_COLUMNS and len(rows) == 3
        assert rows[0]["tag"] == "empty" and abs(float(rows[0]["js_age_s"]) - 0.05) < 1e-9
        assert abs(float(rows[0]["obs_age_s"]) - 0.03) < 1e-9 and rows[0]["obs_valid"] == "1"
        assert rows[1]["obs_valid"] == "nan" and rows[1]["q_gripper"] == "nan"

    # 5) 키 입력
    s = {"tag": "a", "paused": False, "quit": False, "snap": False}
    handle_command("grid_x300_y000_yaw0", s)
    assert s["tag"] == "grid_x300_y000_yaw0"
    handle_command("p", s)
    assert s["paused"]
    assert "사용 불가" in handle_command("bad tag", s) and s["tag"] == "grid_x300_y000_yaw0"
    handle_command("q", s)
    assert s["quit"]
    print("capture_frames selftest PASS")


# ---------------------------------------------------------------- ROS 노드

def run_capture(args: argparse.Namespace) -> None:
    import yaml

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    ros = cfg["ros"]
    topics = {"image": ros["image_topic"], "joints": ros["joint_state_topic"], "cube_obs": ros["cube_topic"]}
    session = args.session or time.strftime("%H%M%S")
    root = Path(args.out) / time.strftime("%Y%m%d")
    store = FrameStore(root, session)
    write_meta(store.dir / "meta.yaml", args, topics)

    import rclpy
    from rclpy.executors import ExternalShutdownException
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Image, JointState
    from std_msgs.msg import Float64MultiArray

    state = {"tag": args.tag, "paused": False, "quit": False, "snap": False}
    lat = Latest()
    gate = RateGate(args.hz)
    t_start = time.monotonic()
    stats = {"recv": 0, "last_print": time.monotonic()}

    class Capture(Node):
        def __init__(self) -> None:
            super().__init__("capture_frames")
            self.create_subscription(Image, topics["image"], self.on_image, qos_profile_sensor_data)
            self.create_subscription(JointState, topics["joints"], self.on_joints, 10)
            self.create_subscription(Float64MultiArray, topics["cube_obs"], self.on_obs, 10)

        def on_joints(self, msg: JointState) -> None:
            lat.js_stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
            lat.q = joint_vector(list(msg.name), list(msg.position))

        def on_obs(self, msg: Float64MultiArray) -> None:
            d = list(msg.data) + [math.nan] * 5
            lat.obs = tuple(float(v) for v in d[:5])

        def on_image(self, msg: Image) -> None:
            stats["recv"] += 1
            stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
            snap = state["snap"]
            if not snap and (state["paused"] or not gate.ready(stamp)):
                return
            state["snap"] = False
            img = image_from_fields(msg.data, msg.height, msg.width, msg.step, msg.encoding)
            store.save(img, state["tag"], stamp, time.time(), lat)
            if args.max_frames and store.n >= args.max_frames:
                state["quit"] = True

    def stdin_loop() -> None:
        for line in sys.stdin:
            out = handle_command(line, state)
            if out:
                print(f"[capture] {out}", flush=True)
            if state["quit"]:
                break

    rclpy.init()
    node = Capture()
    threading.Thread(target=stdin_loop, daemon=True).start()
    print(f"[capture] {store.dir}  태그={state['tag']}  {args.hz} Hz 저장. 키: <태그>/p/s/q", flush=True)
    try:
        while rclpy.ok() and not state["quit"]:
            # 잠들지 않는 spin_once 반복 = rclpy.spin 과 같다(콜백이 있으면 바로 처리, 없을 때만 최대 0.1 s 대기).
            # 12/09 계단 도구 결함은 spin_once 사이에 고정 sleep 을 둔 탓이었다.
            rclpy.spin_once(node, timeout_sec=0.1)
            now = time.monotonic()
            if args.sec and now - t_start >= args.sec:
                break
            if now - stats["last_print"] >= 5.0:
                stats["last_print"] = now
                age = time.time() - lat.js_stamp if not math.isnan(lat.js_stamp) else math.nan
                print(f"[capture] 수신 {stats['recv']}  저장 {store.n}  태그별 {store.per_tag}  "
                      f"{'(일시정지)' if state['paused'] else ''} js_age≈{age:.2f}s", flush=True)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        store.close()
        node.destroy_node()
        rclpy.try_shutdown()
        print(f"[capture] 종료: {store.dir}  총 {store.n}장  태그별 {store.per_tag}", flush=True)
        if stats["recv"] == 0:
            print("[capture] 경고: /top_cam 을 한 장도 받지 못했다 (ROS_DOMAIN_ID·FASTRTPS 설정, docs/25 §0)", flush=True)


def run_fake_pub(args: argparse.Namespace) -> None:
    """리허설용: 체커 + 주황 사각형 영상(20 Hz)과 관절 상태(20 Hz)를 발행한다."""
    import cv2
    import rclpy
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Image, JointState

    rclpy.init()
    node = rclpy.create_node("fake_top_cam")
    pub_img = node.create_publisher(Image, "/top_cam", qos_profile_sensor_data)
    pub_js = node.create_publisher(JointState, "/real/joint_states", 10)
    base = np.full((480, 640, 3), 255, np.uint8)
    for i in range(0, 640, 40):
        for j in range(0, 480, 40):
            if (i // 40 + j // 40) % 2:
                base[j:j + 40, i:i + 40] = 30
    k = 0

    def tick() -> None:
        nonlocal k
        img = base.copy()
        c = (320 + int(60 * math.sin(k * 0.05)), 240)
        box = cv2.boxPoints(((float(c[0]), float(c[1])), (20.0, 15.0), float(k % 90)))
        cv2.fillPoly(img, [box.astype(np.int32)], (0, 120, 255))
        now = node.get_clock().now().to_msg()
        m = Image()
        m.header.stamp, m.header.frame_id = now, "top_camera"
        m.height, m.width, m.encoding, m.step = 480, 640, "bgr8", 640 * 3
        m.data = array.array("B", img.tobytes())    # bytes 대입은 프레임당 ~170 ms (docs/27 A2)
        pub_img.publish(m)
        js = JointState()
        js.header.stamp = now
        js.name = list(JOINT_NAMES)
        js.position = [0.0, 1.0 + 0.1 * math.sin(k * 0.1), -1.0, 0.5, 0.0, 0.6]
        pub_js.publish(js)
        k += 1

    node.create_timer(0.05, tick)
    print("[fake-pub] /top_cam, /real/joint_states 20 Hz 발행 (Ctrl+C 종료)", flush=True)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", nargs="?", default="capture", choices=["capture", "fake-pub"])
    ap.add_argument("--config", default="real/config/real.yaml")
    ap.add_argument("--out", default="logs/yolo/real")
    ap.add_argument("--session", default=None, help="세션 폴더 이름 (기본: 시작 시각 HHMMSS). 같은 이름이면 이어쓴다")
    ap.add_argument("--tag", default="untagged")
    ap.add_argument("--hz", type=float, default=4.0, help="저장 주기 (0 = 받은 프레임 전부)")
    ap.add_argument("--sec", type=float, default=0.0, help="이 시간이 지나면 종료 (0 = 무제한)")
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        selftest()
    elif args.mode == "fake-pub":
        run_fake_pub(args)
    else:
        run_capture(args)


if __name__ == "__main__":
    main()
