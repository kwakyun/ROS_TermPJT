"""W8 A2a 버스 예산 표 (hardware_interface.estimate_bus_time_s). 실측은 arm_io 틱 통계(docs/26 D4)로 대체해야 한다."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "jetson_ws" / "src" / "termproject_hw"))
from termproject_hw.hardware_interface import estimate_bus_time_s, load_joint_config  # noqa: E402
jc = load_joint_config(str(ROOT / "jetson_ws/src/termproject_hw/config/joints.yaml"))
n, baud, pub = len(jc.joint_names), jc.baudrate, jc.publish_hz
SC = [("S1 sync write + sync read", dict(write="sync", read="sync")),
      ("S2 sync write + 개별 read", dict(write="sync", read="each")),
      ("S3 개별 write(응답) + 개별 read", dict(write="each", read="each")),
      ("S4 S3 + 매 쓰기 토크 ON", dict(write="each", read="each", torque_write_each=True))]
print(f"n={n} baud={baud} publish_hz={pub}")
print("| 시나리오 | RTT ms | 쓰기 B / ms | 읽기 B / ms | 최악 틱(쓰기+읽기) ms | 50 Hz 여유 | 100 Hz 여유 | 버스 점유 50 / 100 Hz |")
print("|---|---|---|---|---|---|---|---|")
for name, kw in SC:
    for rtt in (0.001, 0.002):
        b = estimate_bus_time_s(n=n, baud=baud, rtt_s=rtt, **kw)
        w, r = b["write_s"] * 1e3, b["read_s"] * 1e3
        worst = w + r
        occ = lambda hz: (w * hz + r * pub) / 10.0   # % of 1 s
        print(f"| {name} | {rtt*1e3:.0f} | {b['write_bytes']:.0f} / {w:.2f} | {b['read_bytes']:.0f} / {r:.2f} | {worst:.2f} | "
              f"{(20.0 - worst) / 20.0 * 100:+.0f} % | {(10.0 - worst) / 10.0 * 100:+.0f} % | {occ(50):.0f} % / {occ(100):.0f} % |")
