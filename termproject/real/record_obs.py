"""Step 3-1 관측 기록: /cube_obs 를 N초 동안 받아 logs/obs_eval/<이름>.csv 로 저장.

python3 real/record_obs.py obs_270_000_yaw0            (기본 10초)
python3 real/record_obs.py obs_330_m060_yaw30 --sec 10

`ros2 topic echo ... > file` + timeout 은 출력 버퍼가 저장되지 않아 빈 파일이 될 수 있어 이 스크립트를 쓴다.
저장 형식: 한 줄에 x,y,yaw,valid,stamp  (tools/analyze_obs_eval.py 가 그대로 읽음)
"""
from __future__ import annotations

import argparse
import math
import time
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("name", help="파일 이름 (예: obs_270_000_yaw0, .csv 생략 가능)")
    ap.add_argument("--sec", type=float, default=10.0)
    ap.add_argument("--dir", default="logs/obs_eval")
    ap.add_argument("--topic", default="/cube_obs")
    args = ap.parse_args()

    import rclpy
    from std_msgs.msg import Float64MultiArray

    name = args.name if args.name.endswith(".csv") else args.name + ".csv"
    out = Path(args.dir) / name
    out.parent.mkdir(parents=True, exist_ok=True)
    rows: list[list[float]] = []

    rclpy.init()
    node = rclpy.create_node("record_obs")
    node.create_subscription(Float64MultiArray, args.topic, lambda m: rows.append(list(m.data)), 10)
    print(f"{args.topic} {args.sec:.0f}초 기록 중... (큐브·손 움직이지 마세요)")
    t_end = time.monotonic() + args.sec
    try:
        while time.monotonic() < t_end:
            rclpy.spin_once(node, timeout_sec=0.1)
    finally:
        node.destroy_node()
        rclpy.try_shutdown()

    with out.open("w", encoding="utf-8") as f:
        f.write("x,y,yaw,valid,stamp\n")
        for r in rows:
            if len(r) >= 5:
                f.write(",".join(f"{v:.6f}" for v in r[:5]) + "\n")

    valid = [r for r in rows if len(r) >= 5 and r[3] > 0.5]
    print(f"저장: {out}  수신 {len(rows)}개, 유효 {len(valid)}개 ({len(valid) / max(len(rows), 1) * 100:.0f}%)")
    if not rows:
        print("[실패] 메시지를 하나도 못 받음 → cube_detector.py 실행 여부, ROS_DOMAIN_ID 확인 후 다시 기록하세요.")
    elif not valid:
        print("[실패] 큐브 검출 없음 → /cube_debug 에서 초록 상자가 보이는지 확인 후 다시 기록하세요.")
    else:
        n = len(valid)
        mx = sum(r[0] for r in valid) / n
        my = sum(r[1] for r in valid) / n
        s4 = sum(math.sin(4 * r[2]) for r in valid) / n     # 90° 주기 평균 (±45° 경계 안전)
        c4 = sum(math.cos(4 * r[2]) for r in valid) / n
        myaw = math.degrees(math.atan2(s4, c4) / 4)
        print(f"평균: x={mx:.4f}  y={my:+.4f}  yaw={myaw:+.1f}°   ← 파일 이름의 참값과 크게(>1 cm) 다르면 배치/이름 확인")


if __name__ == "__main__":
    main()
