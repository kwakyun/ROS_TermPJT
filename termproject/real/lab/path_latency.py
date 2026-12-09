"""D6: 계단 시험 경로 지연 분해 (PC 발행 → arm_io 수신 → 서보 움직임 → PC 수신 → 측정 도구 CSV).

배경: 12/07 계단 로그만으로 피팅하면 순수 지연 D 가 0.25~0.30 s 다. 주행 로그 기반 servo_fit.yaml 은 0.05 s 다
(reports/band_comp/refit_1207). 이 도구는 그 차이가 경로의 어느 구간에서 생기는지 같은 시계로 잰다.

시각 출처 (코드 확인, jetson_ws·servo_step_test 는 수정하지 않음):
  t_pub   /joint_targets header.stamp   PC 벽시계. servo_step_test.send_pol 이 발행 직전에 get_clock().now() 로 찍는다
  t_acc   arm_io 로그 'Accepted real-arm target: …'   Jetson 벽시계. _on_target 이 메시지마다 INFO 로 남긴다 (값은 소수 3자리)
  (쓰기)  arm_io 는 서보 쓰기 시각을 남기지 않는다 → t_acc 뒤 다음 제어 틱(≤ 1/control_hz)으로 상한만 둔다
  t_move  /real/joint_states header.stamp   Jetson 벽시계. _read_and_publish 가 읽기를 마친 뒤 찍는다 (20 Hz)
  t_recv  기록기의 수신 시각               PC 벽시계 (rclpy.spin, 모든 콜백 처리 → 큐 적체 없음)
  CSV     servo_step_test CSV 의 첫 움직임 표본   그 도구가 실제로 본 시각 (spin_once 로 루프당 콜백 1개만 처리)
두 벽시계의 차 offset = Jetson − PC 는 `offset` 하위 명령으로 잰다 (ssh 한 세션 안 왕복, 최소 RTT 표본).
PC 시계만 쓰는 구간 t_recv − t_pub 는 offset 없이도 정확하다.

실행 (termproject/ 에서, PC ROS 환경):
  python3 real/lab/path_latency.py offset --host <user>@<jetson> --out logs/real/clock_offset_<ts>.yaml
  python3 real/lab/path_latency.py record --out logs/real/latency_<tag>.csv      # 계단 시험과 동시에, Ctrl+C 로 끝
  python3 real/lab/path_latency.py analyze --rec logs/real/latency_<tag>.csv [--arm-log arm_io_<..>.log]
         [--offset logs/real/clock_offset_<ts>.yaml] [--step-csv logs/real/servo_step_<..>.csv]
  python3 real/lab/path_latency.py probe --log logs/real/probe_<tag>.csv -- <servo_step_test 인자>   # 도구 내부 대기
  python3 real/lab/path_latency.py fake-arm [--lag-s 0]        # 오프라인 시연용 이상 서보 (arm_io 와 같은 토픽·로그 형식)
  python3 real/lab/path_latency.py --selftest
"""
from __future__ import annotations

import argparse
import csv
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

JOINT_NAMES = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
REC_COLUMNS = ["kind", "recv_wall", "stamp", *[f"q_{n}" for n in JOINT_NAMES]]
STEP_JUMP_RAD = 0.004          # 연속 목표 사이 이 이상 바뀌면 계단 시작 (servo_step_test 최소 진폭 0.005)
MOVE_THRESH_RAD = 0.0025       # servo_step_test --move-thresh 기본값과 같은 움직임 판정
ACC_RE = re.compile(r"\[(?:INFO|WARN|ERROR)\]\s*\[(\d+(?:\.\d+)?)\]\s*\[arm_io\]:\s*Accepted real-arm target:\s*(.*?)\s*rad")
LOG_FORMAT = "[{severity}] [{time}] [{name}]: {message}"   # arm_io 실행 시 RCUTILS_CONSOLE_OUTPUT_FORMAT 로 고정


def _topics() -> tuple[str, str]:
    ros = yaml.safe_load((ROOT / "real/config/real.yaml").read_text(encoding="utf-8"))["ros"]
    return ros["joint_target_topic"], ros["joint_state_topic"]


def _stamp(msg) -> float:
    return float(msg.header.stamp.sec) + 1e-9 * float(msg.header.stamp.nanosec)


# ========================================================================= record (PC)
def cmd_record(out: Path, duration_s: float | None) -> int:
    import rclpy
    from rclpy.node import Node
    from sensor_msgs.msg import JointState

    tgt_topic, js_topic = _topics()
    out.parent.mkdir(parents=True, exist_ok=True)
    f = out.open("w", newline="", encoding="utf-8")
    w = csv.writer(f)
    w.writerow(REC_COLUMNS)

    class Rec(Node):
        def __init__(self) -> None:
            super().__init__("path_latency_recorder")
            self.n = {"tgt": 0, "js": 0}
            self.create_subscription(JointState, tgt_topic, lambda m: self.on(m, "tgt"), 50)
            self.create_subscription(JointState, js_topic, lambda m: self.on(m, "js"), 50)

        def on(self, msg, kind: str) -> None:
            recv = time.time()
            pos = dict(zip(msg.name, msg.position))
            w.writerow([kind, f"{recv:.6f}", f"{_stamp(msg):.6f}",
                        *[f"{pos[n]:.5f}" if n in pos else "" for n in JOINT_NAMES]])
            self.n[kind] += 1

    rclpy.init()
    node = Rec()
    t_end = None if duration_s is None else time.monotonic() + duration_s
    print(f"[record] {tgt_topic} + {js_topic} → {out} (Ctrl+C 로 끝)", flush=True)
    try:
        while rclpy.ok() and (t_end is None or time.monotonic() < t_end):
            rclpy.spin_once(node, timeout_sec=0.1)     # 콜백마다 반복 호출 → 적체 없음 (대기 중 콜백은 바로 처리)
    except KeyboardInterrupt:
        pass
    finally:
        f.close()
        print(f"[record] tgt {node.n['tgt']} / js {node.n['js']} 행 저장", flush=True)
        node.destroy_node()
        rclpy.try_shutdown()
    return 0


# ========================================================================= offset (PC ↔ Jetson)
REMOTE_ECHO = ("python3 -u -c 'import sys,time; r=sys.stdin.readline; "
               "[print(repr(time.time()),flush=True) for _ in iter(r,\"\")]'")


def cmd_offset(host: str, n: int, out: Path | None) -> dict:
    """ssh 한 세션에서 n 번 왕복. offset = t_jetson − (t0+t1)/2, RTT 하위 20 % 표본의 중앙값."""
    argv = ["bash", "-c", REMOTE_ECHO] if host == "local" else ["ssh", "-T", host, REMOTE_ECHO]
    p = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
    samples = []
    try:
        for _ in range(n):
            t0 = time.time()
            p.stdin.write("x\n")
            p.stdin.flush()
            line = p.stdout.readline()
            t1 = time.time()
            if not line:
                raise RuntimeError("원격 응답 없음 (ssh 접속·python3 확인)")
            samples.append((t1 - t0, float(line) - 0.5 * (t0 + t1)))
            time.sleep(0.05)
    finally:
        p.stdin.close()
        p.wait(timeout=5)
    samples.sort()
    best = samples[: max(3, len(samples) // 5)]
    res = {"host": host, "n": n, "offset_s": round(statistics.median(o for _, o in best), 6),
           "rtt_min_ms": round(1000 * samples[0][0], 2), "rtt_med_ms": round(1000 * statistics.median(r for r, _ in samples), 2),
           "offset_spread_ms": round(1000 * (max(o for _, o in best) - min(o for _, o in best)), 2),
           "t_pc": round(time.time(), 3), "meaning": "offset = Jetson 벽시계 − PC 벽시계 [s]"}
    print(yaml.safe_dump(res, sort_keys=False, allow_unicode=True), end="")
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(yaml.safe_dump(res, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return res


# ========================================================================= fake-arm (오프라인 시연)
def cmd_fake_arm(lag_s: float, init: list[float]) -> int:
    """arm_io 와 같은 토픽·로그 문구의 이상 서보: 목표를 lag_s 뒤 그대로 측정값으로 20 Hz 발행."""
    import collections
    import rclpy
    from rclpy.node import Node
    from sensor_msgs.msg import JointState

    tgt_topic, js_topic = _topics()

    class Fake(Node):
        def __init__(self) -> None:
            super().__init__("arm_io")
            self.q = list(init)
            self.pending = collections.deque()
            self.pub = self.create_publisher(JointState, js_topic, 10)
            self.create_subscription(JointState, tgt_topic, self.on_target, 10)
            self.create_timer(0.05, self.publish)

        def on_target(self, m) -> None:
            pos = dict(zip(m.name, m.position))
            self.pending.append((time.monotonic() + lag_s, pos))
            self.get_logger().info("Accepted real-arm target: "
                                   + ", ".join(f"{k}={v:.3f}" for k, v in pos.items()) + " rad")

        def publish(self) -> None:
            now = time.monotonic()
            while self.pending and self.pending[0][0] <= now:
                pos = self.pending.popleft()[1]
                self.q = [pos.get(n, q) for n, q in zip(JOINT_NAMES, self.q)]
            m = JointState()
            m.header.stamp = self.get_clock().now().to_msg()
            m.name = list(JOINT_NAMES)
            m.position = [float(v) for v in self.q]
            self.pub.publish(m)

    rclpy.init()
    node = Fake()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
    return 0


# ========================================================================= probe (측정 도구 내부)
def cmd_probe(log: Path, tool_args: list[str], module: str = "tools.servo_step_test") -> int:
    """servo_step_test 를 이 프로세스 안에서 실행하되 rclpy Node 의 구독 콜백·발행을 감싸 시각을 남긴다.
    servo_step_test 코드는 바꾸지 않는다 (Node.create_subscription / create_publisher 만 감쌈).
    로그 행: kind(cb|pub), topic, wall(time.time), stamp(header). 같은 측정 메시지의 기록기 수신 시각과 stamp 로
    짝지으면 cb − recv = 도구 안에서 메시지가 기다린 시간 (두 PC 프로세스 같은 시계, offset 불필요)."""
    import runpy
    from rclpy.node import Node

    log.parent.mkdir(parents=True, exist_ok=True)
    f = log.open("w", newline="", encoding="utf-8")
    w = csv.writer(f)
    w.writerow(["kind", "topic", "wall", "stamp"])
    orig_sub, orig_pub = Node.create_subscription, Node.create_publisher

    def sub(self, msg_type, topic, callback, qos, *a, **kw):
        def cb(msg):
            w.writerow(["cb", topic, f"{time.time():.6f}", f"{_stamp(msg):.6f}" if hasattr(msg, "header") else ""])
            return callback(msg)
        return orig_sub(self, msg_type, topic, cb, qos, *a, **kw)

    def pub(self, msg_type, topic, qos, *a, **kw):
        pb = orig_pub(self, msg_type, topic, qos, *a, **kw)
        raw = pb.publish

        def publish(msg):
            raw(msg)
            w.writerow(["pub", topic, f"{time.time():.6f}", f"{_stamp(msg):.6f}" if hasattr(msg, "header") else ""])
        pb.publish = publish
        return pb

    Node.create_subscription, Node.create_publisher = sub, pub
    sys.argv = ["servo_step_test", *tool_args]
    try:
        runpy.run_module(module, run_name="__main__")
    except SystemExit as e:
        return int(e.code or 0)
    finally:
        f.close()
    return 0


def probe_backlog(probe: Path, rec: Path) -> dict:
    """같은 측정 메시지(stamp)의 도구 콜백 시각 − 기록기 수신 시각."""
    _, js = load_rec(rec)
    recv_by_stamp = {round(m["stamp"], 6): m["recv"] for m in js}
    waits = []
    for r in csv.DictReader(open(probe, encoding="utf-8")):
        if r["kind"] == "cb" and r["stamp"]:
            t = recv_by_stamp.get(round(float(r["stamp"]), 6))
            if t is not None:
                waits.append(float(r["wall"]) - t)
    return {"tool_wait_med_s": _median(waits), "tool_wait_p90_s": _pct(waits, 0.9),
            "tool_wait_max_s": round(max(waits), 4) if waits else None, "tool_wait_n": len(waits)}


# ========================================================================= analyze
def load_rec(path: Path) -> tuple[list[dict], list[dict]]:
    tgt, js = [], []
    for r in csv.DictReader(open(path, encoding="utf-8")):
        row = {"recv": float(r["recv_wall"]), "stamp": float(r["stamp"]),
               "q": {n: float(r[f"q_{n}"]) for n in JOINT_NAMES if r[f"q_{n}"] != ""}}
        (tgt if r["kind"] == "tgt" else js).append(row)
    tgt.sort(key=lambda x: x["stamp"])
    js.sort(key=lambda x: x["stamp"])
    return tgt, js


def load_arm_log(path: Path) -> list[tuple[float, dict]]:
    out = []
    for line in open(path, encoding="utf-8", errors="replace"):
        m = ACC_RE.search(line)
        if not m:
            continue
        vals = {}
        for kv in m.group(2).split(","):
            if "=" in kv:
                k, v = kv.strip().split("=")
                vals[k] = float(v)
        out.append((float(m.group(1)), vals))
    return out


def step_events(tgt: list[dict], joints: list[str] | None = None) -> list[dict]:
    """연속 목표에서 한 관절이 STEP_JUMP_RAD 이상 바뀐 첫 메시지 = 계단 시작 (settle 복귀 포함, kind 로 구분 안 함)."""
    ev = []
    for a, b in zip(tgt, tgt[1:]):
        for n in (joints or JOINT_NAMES[:5]):
            if n in a["q"] and n in b["q"] and abs(b["q"][n] - a["q"][n]) >= STEP_JUMP_RAD:
                ev.append({"joint": n, "t_pub": b["stamp"], "recv_tgt": b["recv"], "from": a["q"][n], "to": b["q"][n]})
    return ev


def _median(v):
    v = [x for x in v if x is not None]
    return round(statistics.median(v), 4) if v else None


def _pct(v, p):
    v = sorted(x for x in v if x is not None)
    return round(v[min(len(v) - 1, int(p * (len(v) - 1) + 0.5))], 4) if v else None


def analyze(rec: Path, arm_log: Path | None, offset_s: float | None, step_csv: Path | None,
            joints: list[str] | None, move_thresh: float = MOVE_THRESH_RAD, probe: Path | None = None) -> dict:
    tgt, js = load_rec(rec)
    acc = load_arm_log(arm_log) if arm_log else []
    off = offset_s
    events = step_events(tgt, joints)
    rows = []
    for e in events:
        n, t_pub = e["joint"], e["t_pub"]
        sgn = 1.0 if e["to"] > e["from"] else -1.0
        # 기준 측정값: PC 가 t_pub 전에 받은 마지막 측정 (offset 불필요)
        before = [m for m in js if m["recv"] <= t_pub and n in m["q"]]
        if not before:
            continue
        q0 = before[-1]["q"][n]
        moved = next((m for m in js if m["recv"] > t_pub and n in m["q"] and sgn * (m["q"][n] - q0) >= move_thresh), None)
        r = {"joint": n, "delta": round(e["to"] - e["from"], 4), "t_pub": t_pub,
             "pc_total_s": None if moved is None else round(moved["recv"] - t_pub, 4)}
        if acc:
            # arm_io 가 이 목표를 처음 받아들인 로그 (값 소수 3자리 일치, t_pub 근처 이후)
            lo = t_pub + (off if off is not None else 0.0) - (0.5 if off is None else 0.05)
            a = next((t for t, v in acc if t >= lo and n in v and abs(v[n] - e["to"]) <= 0.0015), None)
            if a is not None:
                if off is not None:
                    r["cmd_leg_s"] = round(a - off - t_pub, 4)              # PC 발행 → arm_io 수신
                if moved is not None:
                    r["plant_leg_s"] = round(moved["stamp"] - a, 4)         # Jetson 시계만: 수신 → 틱 → 서보 → 읽기 끝
        if moved is not None and off is not None:
            r["state_leg_s"] = round(moved["recv"] - (moved["stamp"] - off), 4)   # 측정 발행 → PC 수신
            r["pub_to_move_s"] = round(moved["stamp"] - off - t_pub, 4)
        rows.append(r)
    ages = [m["recv"] - (m["stamp"] - off) for m in js] if off is not None else []
    tgt_ages = [m["recv"] - m["stamp"] for m in tgt]              # 같은 PC 안 발행→기록기 수신 (DDS 로컬)
    js_dt = [b["stamp"] - a["stamp"] for a, b in zip(js, js[1:])]
    summary = {
        "n_events": len(rows),
        "pc_total_med_s": _median([r["pc_total_s"] for r in rows]),
        "pc_total_p90_s": _pct([r["pc_total_s"] for r in rows], 0.9),
        "cmd_leg_med_s": _median([r.get("cmd_leg_s") for r in rows]),
        "plant_leg_med_s": _median([r.get("plant_leg_s") for r in rows]),
        "state_leg_med_s": _median([r.get("state_leg_s") for r in rows]),
        "js_age_med_s": _median(ages), "js_age_p99_s": _pct(ages, 0.99),
        "tgt_local_age_med_s": _median(tgt_ages),
        "js_period_med_s": _median(js_dt), "js_period_max_s": round(max(js_dt), 4) if js_dt else None,
        "offset_s": off, "arm_log": bool(acc),
    }
    if probe:
        summary.update(probe_backlog(probe, rec))
    if step_csv:
        summary.update(tool_lag(step_csv, joints))
        if summary.get("tool_first_move_med_s") is not None and summary["pc_total_med_s"] is not None:
            summary["tool_minus_pc_s"] = round(summary["tool_first_move_med_s"] - summary["pc_total_med_s"], 4)
    return {"summary": summary, "events": rows}


def tool_lag(step_csv: Path, joints: list[str] | None) -> dict:
    """servo_step_test CSV 가 본 첫 움직임 시각 (step 행 t − 첫 step 행 t) 중앙값. 같은 판정 문턱."""
    from tools.servo_step_test import analyze_step_csv
    summ = analyze_step_csv(step_csv)
    rows = list(csv.DictReader(open(step_csv, encoding="utf-8")))
    by = {}
    for r in rows:
        if r["phase"] == "step":
            by.setdefault(int(r["step_id"]), []).append(r)
    firsts = []
    for jn, jd in summ["joints"].items():
        if joints and jn not in joints:
            continue
        for s in jd["steps"]:
            seg = by[s["step_id"]]
            q0, sgn = float(seg[0]["q_before_rad"]), (1.0 if float(seg[0]["delta_rad"]) > 0 else -1.0)
            t0 = float(seg[0]["t"])
            hit = next((float(r["t"]) - t0 for r in seg if sgn * (float(r["meas_rad"]) - q0) >= MOVE_THRESH_RAD), None)
            firsts.append(hit)
    return {"tool_first_move_med_s": _median(firsts), "tool_n_steps": len(firsts)}


def print_report(res: dict) -> None:
    s = res["summary"]
    print(yaml.safe_dump(s, sort_keys=False, allow_unicode=True), end="")
    print("구간: cmd_leg = PC 발행→arm_io 수신 | plant_leg = arm_io 수신→(틱 ≤1/control_hz)→서보→움직인 측정의 읽기 끝"
          " | state_leg = 측정 발행→PC 수신 | pc_total = PC 발행→움직인 측정 PC 수신 (PC 시계만)"
          " | tool_minus_pc = servo_step_test CSV 가 본 첫 움직임 − pc_total | tool_wait = 같은 측정 메시지의 도구 콜백 − 기록기 수신")


# ========================================================================= selftest
def selftest() -> int:
    import tempfile
    off = 2.0          # Jetson 이 PC 보다 2 s 빠름
    with tempfile.TemporaryDirectory() as td:
        rec = Path(td) / "rec.csv"
        log = Path(td) / "arm.log"
        with rec.open("w", newline="", encoding="utf-8") as f, log.open("w", encoding="utf-8") as lf:
            w = csv.writer(f)
            w.writerow(REC_COLUMNS)
            q_tgt, q_meas = 0.5, 0.5
            t_step = 1.0
            for k in range(60):                       # PC 20 Hz 목표, 1.0 s 에 +0.03 계단
                t = 0.05 * k
                q_tgt = 0.53 if t >= t_step else 0.5
                w.writerow(["tgt", f"{1000 + t + 0.001:.6f}", f"{1000 + t:.6f}", "", f"{q_tgt:.5f}", "", "", "", ""])
                lf.write(f"[INFO] [{1000 + t + off + 0.010:.6f}] [arm_io]: Accepted real-arm target: "
                         f"shoulder_lift={q_tgt:.3f} rad\n")
            for k in range(60):                       # Jetson 20 Hz 측정, 계단 수신 뒤 0.100 s 부터 움직임
                tj = 1000 + off + 0.025 + 0.05 * k
                q_meas = 0.53 if tj - off >= 1000 + t_step + 0.010 + 0.100 else 0.5
                w.writerow(["js", f"{tj - off + 0.004:.6f}", f"{tj:.6f}", "0", f"{q_meas:.5f}", "0", "0", "0", "0"])
        res = analyze(rec, log, off, None, ["shoulder_lift"])
        ev = [e for e in res["events"] if e["delta"] > 0][0]
        assert abs(ev["cmd_leg_s"] - 0.010) < 1e-3, ev
        assert 0.100 <= ev["plant_leg_s"] <= 0.150, ev      # 움직임 시작 0.100 + 20 Hz 표본 대기 ≤ 0.05
        assert abs(ev["state_leg_s"] - 0.004) < 1e-3, ev
        assert abs(ev["pc_total_s"] - (ev["cmd_leg_s"] + ev["plant_leg_s"] + ev["state_leg_s"])) < 1e-3, ev
        assert ACC_RE.search("[INFO] [1765.5] [arm_io]: Accepted real-arm target: shoulder_lift=0.530, elbow_flex=-0.700 rad")
    if subprocess.call(["bash", "-c", "command -v python3 >/dev/null"]) == 0:
        o = cmd_offset("local", 10, None)
        assert abs(o["offset_s"]) < 0.01, o
    print("path_latency selftest OK")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--selftest", action="store_true")
    sub = ap.add_subparsers(dest="cmd")
    r = sub.add_parser("record")
    r.add_argument("--out", required=True)
    r.add_argument("--duration-s", type=float, default=None)
    o = sub.add_parser("offset")
    o.add_argument("--host", required=True, help="<user>@<jetson> (local = 이 PC, 시험용)")
    o.add_argument("--n", type=int, default=50)
    o.add_argument("--out", default=None)
    fa = sub.add_parser("fake-arm")
    fa.add_argument("--lag-s", type=float, default=0.0)
    fa.add_argument("--init", type=float, nargs=6, default=[0.0, 0.7, -0.7, 1.5, 0.0, 0.55])
    an = sub.add_parser("analyze")
    an.add_argument("--rec", required=True)
    an.add_argument("--arm-log", default=None)
    an.add_argument("--offset", default=None, help="offset YAML 또는 숫자 [s]")
    an.add_argument("--step-csv", default=None)
    an.add_argument("--joints", nargs="*", default=None)
    an.add_argument("--probe", default=None, help="probe 로그 (도구 내부 대기)")
    an.add_argument("--out", default=None)
    if sys.argv[1:2] == ["probe"]:          # probe --log X -- <servo_step_test 인자>
        rest = sys.argv[2:]
        tool = rest[rest.index("--") + 1:] if "--" in rest else []
        head = rest[:rest.index("--")] if "--" in rest else rest
        module = "tools.servo_step_test"
        if len(head) == 4 and head[2] == "--module":      # 비교 시험용 (예: 수정 전 사본)
            module = head[3]
            head = head[:2]
        if head[:1] != ["--log"] or len(head) != 2:
            ap.error("사용법: path_latency.py probe --log <csv> [--module M] -- <servo_step_test 인자>")
        return cmd_probe(Path(head[1]), tool, module)
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    if a.cmd == "record":
        return cmd_record(Path(a.out), a.duration_s)
    if a.cmd == "offset":
        cmd_offset(a.host, a.n, Path(a.out) if a.out else None)
        return 0
    if a.cmd == "fake-arm":
        return cmd_fake_arm(a.lag_s, a.init)
    if a.cmd == "analyze":
        off = None
        if a.offset:
            try:
                off = float(a.offset)
            except ValueError:
                off = float(yaml.safe_load(Path(a.offset).read_text(encoding="utf-8"))["offset_s"])
        res = analyze(Path(a.rec), Path(a.arm_log) if a.arm_log else None, off,
                      Path(a.step_csv) if a.step_csv else None, a.joints,
                      probe=Path(a.probe) if a.probe else None)
        print_report(res)
        if a.out:
            Path(a.out).write_text(yaml.safe_dump(res, sort_keys=False, allow_unicode=True), encoding="utf-8")
        return 0
    ap.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
