"""천장 카메라 → base_link 호모그래피 보정 도구 (OpenCV 창에서 클릭).

작업판 체커 한 칸 = 60 mm, 빨간 인쇄 기준점 = (0.270, 0.000) 은 체커 꼭짓점이다.
따라서 체커 꼭짓점 좌표는 x = 0.270 + 0.060·i, y = 0.060·j 로 정확히 알 수 있다.

사용
 1) 이미지 준비: Jetson 에서 /top_cam 한 장 저장
      python3 real/calibrate_homography.py --grab /tmp/topcam.png      (ROS 환경에서 실행)
 2) 보정:  python3 real/calibrate_homography.py --image /tmp/topcam.png --out real/config/homography.yaml
    창에 표시되는 순서대로 꼭짓점을 클릭한다 (u: 되돌리기, s: 계산·저장, q: 종료).
 3) 확인:  python3 real/calibrate_homography.py --image /tmp/topcam.png --check real/config/homography.yaml
    체커 격자를 다시 그려 겹치는지 보고, 클릭한 점의 재투영 오차(mm)를 출력한다.
 4) (선택) 카메라 높이·직하점을 나중에 실측했으면 클릭 없이 값만 갱신:
      python3 real/calibrate_homography.py --set-camera real/config/homography.yaml \
              --camera-height 0.51 --camera-nadir 0.291 0.038
    두 값은 큐브 윗면 시차 보정에만 쓰이며 H·RMS 와 무관하다. 생략하면 시뮬 값이 들어간다.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import yaml

# 기본 클릭 순서: 빨간 점 주변 체커 꼭짓점 (위·아래·왼쪽·오른쪽은 과제 안내 탑뷰 기준: 위 +X, 왼쪽 +Y)
DEFAULT_POINTS = [
    (0.270, 0.000), (0.390, 0.000), (0.150, 0.000),
    (0.270, 0.120), (0.270, -0.120), (0.390, 0.120), (0.390, -0.120),
    (0.150, 0.120), (0.150, -0.120), (0.450, 0.060), (0.450, -0.060),
]
# 시뮬레이션 top_view 카메라 위치(참고값). 실물은 줄자로 재서 바꾼다.
SIM_CAMERA_NADIR = (0.29084, 0.03815)
SIM_CAMERA_HEIGHT = 0.5091 + 0.0048


def grab_frame(path: str, topic: str = "/top_cam") -> None:
    import rclpy
    from cv_bridge import CvBridge
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Image
    rclpy.init()
    node = rclpy.create_node("grab_topcam")
    got = {}
    node.create_subscription(Image, topic, lambda m: got.setdefault("img", m), qos_profile_sensor_data)
    while rclpy.ok() and "img" not in got:
        rclpy.spin_once(node, timeout_sec=0.5)
    cv2.imwrite(path, CvBridge().imgmsg_to_cv2(got["img"], "bgr8"))
    print(f"saved {path}")
    node.destroy_node()
    rclpy.shutdown()


def draw_grid(img, H_inv):
    out = img.copy()
    for i in range(-3, 6):
        x = 0.270 + 0.06 * i
        a = cv2.perspectiveTransform(np.array([[[x, -0.24]]]), H_inv)[0, 0]
        b = cv2.perspectiveTransform(np.array([[[x, 0.24]]]), H_inv)[0, 0]
        cv2.line(out, tuple(a.astype(int)), tuple(b.astype(int)), (0, 255, 255), 1)
    for j in range(-4, 5):
        y = 0.06 * j
        a = cv2.perspectiveTransform(np.array([[[0.09, y]]]), H_inv)[0, 0]
        b = cv2.perspectiveTransform(np.array([[[0.51, y]]]), H_inv)[0, 0]
        cv2.line(out, tuple(a.astype(int)), tuple(b.astype(int)), (0, 255, 255), 1)
    # 목표 영역 50x50 mm
    sq = np.array([[[0.365, -0.025]], [[0.415, -0.025]], [[0.415, 0.025]], [[0.365, 0.025]]])
    cv2.polylines(out, [cv2.perspectiveTransform(sq, H_inv).astype(int)], True, (0, 0, 255), 2)
    return out


def resolve_camera_params(args) -> tuple[float, list[float], str, bool]:
    """카메라 높이·직하점 결정: CLI 인자 → 기존 out YAML 유지 → 시뮬 기본값."""
    cli_measured = args.camera_height is not None and args.camera_nadir is not None
    if not args.set_camera and (args.camera_height is None or args.camera_nadir is None):
        out_path = Path(args.out)
        if out_path.exists():
            prev = yaml.safe_load(out_path.read_text(encoding="utf-8")) or {}
            if "camera_height_m" in prev and "camera_nadir_xy" in prev:
                h = float(args.camera_height) if args.camera_height is not None else float(prev["camera_height_m"])
                nadir = list(map(float, args.camera_nadir)) if args.camera_nadir is not None else list(map(float, prev["camera_nadir_xy"]))
                src = "measured" if cli_measured else str(prev.get("camera_source", "preserved"))
                print(f"[안내] 기존 {out_path} 의 카메라 값 유지: height={h}, nadir={nadir} ({src})")
                return h, nadir, src, True
    h = float(args.camera_height) if args.camera_height is not None else SIM_CAMERA_HEIGHT
    nadir = list(map(float, args.camera_nadir)) if args.camera_nadir is not None else list(SIM_CAMERA_NADIR)
    src = "measured" if cli_measured else "sim_default"
    return h, nadir, src, cli_measured


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--grab", default=None)
    ap.add_argument("--image", default=None)
    ap.add_argument("--out", default="real/config/homography.yaml")
    ap.add_argument("--check", default=None)
    ap.add_argument("--camera-height", type=float, default=None,
                    help="작업판에서 카메라 렌즈까지 높이[m] (생략 시 기존 YAML 또는 시뮬 값 유지)")
    ap.add_argument("--camera-nadir", type=float, nargs=2, default=None,
                    help="카메라 바로 아래 작업판 점의 base_link XY [m] (생략 시 기존 YAML 또는 시뮬 값 유지)")
    ap.add_argument("--set-camera", default=None, metavar="YAML",
                    help="기존 homography.yaml 의 카메라 높이·직하점만 갱신 (클릭 재보정 불필요)")
    args = ap.parse_args()
    measured = args.camera_height is not None and args.camera_nadir is not None
    if args.set_camera:
        if not measured:
            ap.error("--set-camera 는 --camera-height 와 --camera-nadir 를 모두 지정해야 합니다")
        path = Path(args.set_camera)
        d = yaml.safe_load(path.read_text(encoding="utf-8"))
        old = (d.get("camera_height_m"), d.get("camera_nadir_xy"), d.get("camera_source", "unknown"))
        d["camera_height_m"] = float(args.camera_height)
        d["camera_nadir_xy"] = list(map(float, args.camera_nadir))
        d["camera_source"] = "measured"
        path.write_text(yaml.safe_dump(d, sort_keys=False), encoding="utf-8")
        print(f"이전: height={old[0]}, nadir={old[1]} ({old[2]})")
        print(f"갱신: height={d['camera_height_m']}, nadir={d['camera_nadir_xy']} (measured) → {path}")
        return
    if args.grab:
        grab_frame(args.grab)
        return
    img = cv2.imread(args.image)
    if args.check:
        d = yaml.safe_load(Path(args.check).read_text(encoding="utf-8"))
        H = np.asarray(d["H"])
        cv2.imshow("check", draw_grid(img, np.linalg.inv(H)))
        print(f"재투영 오차: 평균 {d['rms_error_mm']:.2f} mm, 최대 {d['max_error_mm']:.2f} mm")
        cv2.waitKey(0)
        return

    args.camera_height, args.camera_nadir, camera_source, has_cam = resolve_camera_params(args)
    if not has_cam:
        print(f"[주의] 기존/실측 카메라 값 없음 → 시뮬 값 사용 (height={args.camera_height:.4f}, "
              f"nadir={tuple(args.camera_nadir)}).")
    print("창에서 표시된 순서대로 꼭짓점 11개 클릭 → s(저장). u=되돌리기, q=저장 없이 종료. "
          "키는 터미널이 아니라 이미지 창을 클릭한 상태에서 영문 입력으로 누르세요.")
    clicks: list[tuple[float, float]] = []
    win = "click checker corners in order"

    def on_mouse(ev, x, y, *_):
        if ev == cv2.EVENT_LBUTTONDOWN and len(clicks) < len(DEFAULT_POINTS):
            clicks.append((x, y))

    cv2.namedWindow(win)
    cv2.setMouseCallback(win, on_mouse)
    while True:
        view = img.copy()
        for k, (u, v) in enumerate(clicks):
            cv2.circle(view, (int(u), int(v)), 4, (0, 0, 255), -1)
            cv2.putText(view, str(k), (int(u) + 5, int(v) - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
        nxt = DEFAULT_POINTS[len(clicks)] if len(clicks) < len(DEFAULT_POINTS) else None
        msg = f"next #{len(clicks)}: (x={nxt[0]:.3f}, y={nxt[1]:+.3f})" if nxt else "all clicked: press s"
        cv2.putText(view, msg + "   [u]ndo [s]ave [q]uit", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
        cv2.imshow(win, view)
        key = cv2.waitKey(30) & 0xFF
        if key == ord("u") and clicks:
            clicks.pop()
        elif key == ord("q"):
            print(f"[종료] q 입력 → 저장하지 않고 끝냈습니다 (클릭 {len(clicks)}/{len(DEFAULT_POINTS)}). "
                  "11개 점을 모두 찍은 뒤 s 를 눌러야 homography.yaml 이 생성됩니다.")
            return
        elif key == ord("s"):
            if len(clicks) < 4:
                print(f"[저장 불가] 최소 4점 필요 (현재 {len(clicks)}점). 11점 모두 클릭을 권장합니다.")
                continue
            if len(clicks) < len(DEFAULT_POINTS):
                print(f"[주의] {len(clicks)}/{len(DEFAULT_POINTS)}점만으로 계산합니다. 정확도를 위해 11점 모두 권장.")
            break
    px = np.array(clicks, dtype=np.float64)
    world = np.array(DEFAULT_POINTS[: len(clicks)], dtype=np.float64)
    H, _ = cv2.findHomography(px, world, 0)
    pred = cv2.perspectiveTransform(px.reshape(-1, 1, 2), H).reshape(-1, 2)
    err = np.linalg.norm(pred - world, axis=1) * 1000
    print("점별 재투영 오차 [mm]:", np.round(err, 2))
    data = {
        "H": H.tolist(), "image_size": [int(img.shape[1]), int(img.shape[0])],
        "points_px": px.tolist(), "points_base": world.tolist(),
        "rms_error_mm": float(np.sqrt(np.mean(err ** 2))), "max_error_mm": float(err.max()),
        "camera_height_m": float(args.camera_height), "camera_nadir_xy": list(map(float, args.camera_nadir)),
        "camera_source": camera_source,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    print(f"saved {args.out}  (RMS {data['rms_error_mm']:.2f} mm)")
    cv2.imshow("check", draw_grid(img, np.linalg.inv(H)))
    cv2.waitKey(0)


if __name__ == "__main__":
    main()
