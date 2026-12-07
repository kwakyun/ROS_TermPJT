"""큐브 배치 도우미: /cube_obs 를 2 Hz 로 읽어 목표 좌표까지 남은 거리를 표시한다 (로봇 명령 없음).

  python3 -m tools.cube_place_guide --target 0.303 0.000        # R0-1 기준점
  python3 -m tools.cube_place_guide --target 0.300 0.000 --tol 3 # R1 고정 위치

x 가 크면 로봇 반대쪽(카메라 화면 아래쪽), y 는 +가 로봇 기준 왼쪽이다.
"""
from __future__ import annotations

import argparse
import math
import time


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=float, nargs=2, default=(0.303, 0.0), help="목표 큐브 중심 [m]")
    ap.add_argument("--tol", type=float, default=3.0, help="허용 오차 [mm]")
    ap.add_argument("--topic", default="/cube_obs")
    args = ap.parse_args()

    import rclpy
    from std_msgs.msg import Float64MultiArray

    rclpy.init()
    node = rclpy.create_node("cube_place_guide")
    last = {"d": None}
    node.create_subscription(Float64MultiArray, args.topic, lambda m: last.__setitem__("d", list(m.data)), 10)
    tx, ty = args.target
    print(f"target ({tx:.3f}, {ty:.3f}) m, tol {args.tol:.0f} mm  — Ctrl+C 로 종료", flush=True)
    try:
        nxt = time.time()
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.05)
            if time.time() < nxt:
                continue
            nxt = time.time() + 0.5
            d = last["d"]
            if d is None or d[3] < 0.5:
                print("  cube: 미검출", flush=True)
                continue
            dx, dy = (d[0] - tx) * 1000, (d[1] - ty) * 1000
            ok = math.hypot(dx, dy) <= args.tol
            hx = f"{abs(dx):4.1f} mm {'로봇 쪽으로' if dx > 0 else '로봇 반대쪽으로'}"
            hy = f"{abs(dy):4.1f} mm {'오른쪽(-y)으로' if dy > 0 else '왼쪽(+y)으로'}"
            print(f"  cube ({d[0]:.4f}, {d[1]:+.4f}) yaw {math.degrees(d[2]):+5.1f}°  | "
                  + ("OK ✓" if ok else f"옮길 양: {hx}, {hy}"), flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
