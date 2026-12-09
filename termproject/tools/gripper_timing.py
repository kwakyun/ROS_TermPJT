"""[R0-3] 그리퍼 열림→닫힘 응답 시간 및 stall 감지 검증 도구 (PC, ROS 2).

(a) 빈 닫힘(empty), (b) 큐브를 손가락 사이에 둔 상태(cube, 시작 전 준비만, 시험 중 개입 금지)에서
열림→닫힘 명령 후 q_gripper 응답을 기록하고 90% 닫힘 시간, 최종 각도, stall 감지 시간을 산출한다.
출력 YAML 은 A5 GripperModel(close_time_s) 및 real.yaml close_hold 파라미터 검증에 사용한다.

실행:
  python3 -m tools.gripper_timing --config real/config/real.yaml --mode both
  python3 -m tools.gripper_timing --analyze logs/real/gripper_timing_YYYYmmdd_HHMMSS.csv
  python3 -m tools.gripper_timing --selftest
"""
from __future__ import annotations

import argparse
import csv
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path
from typing import Sequence

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pickplace.env import DEFAULT_MODEL  # noqa: E402
from pickplace.kinematics import GRIPPER_INDEX, JOINT_NAMES, ArmKinematics  # noqa: E402
from tools.servo_step_test import header_stamp, spin_drain  # noqa: E402  (spin_once 적체 방지 단일 구현)

LEGACY_GRIPPER_CSV_COLUMNS = [
    "t",
    "mode",
    "cmd_gripper_pol",
    "q_gripper_pol",
    "q_gripper_raw",
]
# 12/09 부터 끝에 meas_stamp(그 행 측정의 header.stamp, Jetson 시계) 추가. 기존 열 불변(이름으로 읽음).
# 12/09 이전 CSV 는 측정이 spin_once 큐 적체로 늦게 기록됐을 수 있다 (real/lab/README D6).
GRIPPER_CSV_COLUMNS = [*LEGACY_GRIPPER_CSV_COLUMNS, "meas_stamp"]


def load_configs(config_path: str | Path) -> tuple[dict, dict]:
    """real.yaml 과 연결된 run_config.yaml 을 읽어 반환한다."""
    rcfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    run_name = rcfg["runner"]["run"]
    run_cfg = yaml.safe_load((ROOT / "runs" / run_name / "run_config.yaml").read_text(encoding="utf-8"))
    return rcfg, run_cfg


def build_kinematics(run_cfg: dict) -> ArmKinematics:
    """run_config.yaml 의 IK 설정으로 ArmKinematics 를 초기화한다."""
    c = run_cfg["control"]
    return ArmKinematics(
        DEFAULT_MODEL,
        iterations=c["ik_iterations"],
        damping=c["ik_damping"],
        orientation_weight=c["ik_orientation_weight"],
    )


def raw_to_policy_q(q_raw: Sequence[float], gripper_offset_rad: float) -> np.ndarray:
    """실물 관절각(/real/joint_states)을 정책 좌표로 변환한다."""
    q = np.asarray(q_raw, dtype=float).copy()
    q[GRIPPER_INDEX] -= float(gripper_offset_rad)
    return q


def policy_to_raw_q(
    q_pol: Sequence[float],
    ranges: np.ndarray,
    gripper_offset_rad: float,
    gripper_open_boost_rad: float = 0.0,
    q_meas_pol: Sequence[float] | None = None,
    step_limit: float | None = None,
) -> np.ndarray:
    """정책 좌표를 안전 클립(관절 한계 + 스텝 변화 상한) 후 실물 명령으로 변환한다."""
    q = np.clip(np.asarray(q_pol, dtype=float), ranges[:, 0], ranges[:, 1])
    if q_meas_pol is not None and step_limit is not None:
        j = float(step_limit)
        q_m = np.asarray(q_meas_pol, dtype=float)
        q = np.clip(q, q_m - j, q_m + j)
    q = q.copy()
    boost = float(gripper_open_boost_rad) if q[GRIPPER_INDEX] > 0.3 else 0.0
    g_hi = float(ranges[GRIPPER_INDEX, 1]) + abs(float(gripper_offset_rad)) + max(0.0, float(gripper_open_boost_rad))
    q[GRIPPER_INDEX] = float(
        np.clip(q[GRIPPER_INDEX] + float(gripper_offset_rad) + boost, ranges[GRIPPER_INDEX, 0], g_hi)
    )
    return q


def analyze_gripper_segment(
    t_rel: Sequence[float],
    q_pol: Sequence[float],
    q_raw: Sequence[float] | None = None,
    dt: float = 0.05,
    close_hold_q_rad: float | None = 0.20,
    close_hold_max_s: float = 1.3,
    close_hold_stall_s: float = 0.25,
    stall_eps_rad: float = 0.008,
    min_stall_elapsed_s: float = 0.30,
    grasp_detect_rad: float = -0.05,
) -> dict:
    """그리퍼 닫힘 시계열에서 90% 닫힘 시간, 최종 각도, stall 감지 시간을 계산한다."""
    t_arr = np.asarray(t_rel, dtype=float)
    qp = np.asarray(q_pol, dtype=float)
    qr = np.asarray(q_raw, dtype=float) if q_raw is not None else qp.copy()
    if len(t_arr) < 3:
        raise ValueError("Need at least 3 samples to analyze gripper timing")

    q_start_pol = float(qp[0])
    q_start_raw = float(qr[0])
    tail_n = max(1, min(5, len(qp) // 5))
    q_final_pol = float(np.median(qp[-tail_n:]))
    q_final_raw = float(np.median(qr[-tail_n:]))
    travel = q_start_pol - q_final_pol

    close_time_90_s = None
    if travel > 0.02:
        target_90 = q_start_pol - 0.90 * travel
        hits = np.where(qp <= target_90)[0]
        if len(hits) > 0:
            idx = int(hits[0])
            if idx == 0:
                close_time_90_s = float(t_arr[0])
            else:
                g0, g1 = float(qp[idx - 1]), float(qp[idx])
                t0, t1 = float(t_arr[idx - 1]), float(t_arr[idx])
                if abs(g0 - g1) < 1e-12:
                    close_time_90_s = t1
                else:
                    frac = float(np.clip((g0 - target_90) / (g0 - g1), 0.0, 1.0))
                    close_time_90_s = t0 + frac * (t1 - t0)

    # RealRunnerAdapter(policy_runner.py) 와 동일한 정지(stall) 및 hold_close 해제 시점 계산
    last_g = float(qp[0])
    stall_acc = 0.0
    stall_detect_time_s = None
    physical_stop_time_s = None
    close_hold_release_s = None
    close_hold_release_reason = None

    for k in range(len(t_arr)):
        t_now = float(t_arr[k])
        dt_k = float(t_arr[k] - t_arr[k - 1]) if k > 0 else float(dt)
        g_now = float(qp[k])
        if abs(g_now - last_g) < float(stall_eps_rad):
            stall_acc += dt_k
        else:
            stall_acc = 0.0
            last_g = g_now

        if stall_detect_time_s is None and t_now >= float(min_stall_elapsed_s) and stall_acc >= float(close_hold_stall_s):
            stall_detect_time_s = t_now
            physical_stop_time_s = max(0.0, t_now - stall_acc)

        if close_hold_release_s is None and close_hold_q_rad is not None:
            if g_now <= float(close_hold_q_rad):
                close_hold_release_s = t_now
                close_hold_release_reason = "q_thresh"
            elif t_now >= float(close_hold_max_s):
                close_hold_release_s = t_now
                close_hold_release_reason = "max_s"
            elif t_now >= float(min_stall_elapsed_s) and stall_acc >= float(close_hold_stall_s):
                close_hold_release_s = t_now
                close_hold_release_reason = "stall"

    return {
        "n_samples": len(t_arr),
        "duration_s": round(float(t_arr[-1] - t_arr[0]), 4),
        "q_start_pol": round(q_start_pol, 5),
        "q_start_raw": round(q_start_raw, 5),
        "q_final_pol": round(q_final_pol, 5),
        "q_final_raw": round(q_final_raw, 5),
        "travel_rad": round(float(travel), 5),
        "close_time_s": round(float(close_time_90_s), 4) if close_time_90_s is not None else None,
        "physical_stop_time_s": round(float(physical_stop_time_s), 4) if physical_stop_time_s is not None else None,
        "stall_detect_time_s": round(float(stall_detect_time_s), 4) if stall_detect_time_s is not None else None,
        "close_hold_release_s": round(float(close_hold_release_s), 4) if close_hold_release_s is not None else None,
        "close_hold_release_reason": close_hold_release_reason,
        "above_grasp_detect": bool(q_final_pol > float(grasp_detect_rad)),
    }


def analyze_gripper_csv(
    csv_path: str | Path,
    dt: float = 0.05,
    close_hold_q_rad: float | None = 0.20,
    close_hold_max_s: float = 1.3,
    close_hold_stall_s: float = 0.25,
    grasp_detect_rad: float = -0.05,
) -> dict:
    """저장된 그리퍼 타이밍 CSV 를 모드별(empty, cube)로 분석해 A5 GripperModel 호환 요약을 반환한다."""
    rows = list(csv.DictReader(Path(csv_path).open(encoding="utf-8")))
    if not rows:
        raise ValueError(f"Gripper timing CSV is empty: {csv_path}")

    by_mode: dict[str, list[dict]] = {}
    for r in rows:
        by_mode.setdefault(r["mode"], []).append(r)

    modes_out: dict[str, dict] = {}
    for mode_name, seg in by_mode.items():
        t0 = float(seg[0]["t"])
        t_rel = [float(r["t"]) - t0 for r in seg]
        q_pol = [float(r["q_gripper_pol"]) for r in seg]
        q_raw = [float(r["q_gripper_raw"]) for r in seg]
        modes_out[mode_name] = analyze_gripper_segment(
            t_rel=t_rel,
            q_pol=q_pol,
            q_raw=q_raw,
            dt=dt,
            close_hold_q_rad=close_hold_q_rad,
            close_hold_max_s=close_hold_max_s,
            close_hold_stall_s=close_hold_stall_s,
            grasp_detect_rad=grasp_detect_rad,
        )

    primary = modes_out.get("empty") or next(iter(modes_out.values()))
    summary: dict = {
        "close_time_s": primary["close_time_s"],
        "modes": modes_out,
    }
    if "empty" in modes_out and "cube" in modes_out:
        q_e = modes_out["empty"]["q_final_pol"]
        q_c = modes_out["cube"]["q_final_pol"]
        summary["grasp_detect_rad_cfg"] = float(grasp_detect_rad)
        summary["grasp_detect_valid"] = bool(q_e < float(grasp_detect_rad) < q_c)
        summary["grasp_detect_midpoint_rad"] = round(0.5 * (q_e + q_c), 5)
    return summary


def confirm_no_concurrent_runner(joint_target_topic: str, auto_yes: bool = False) -> bool:
    """policy_runner.py 와의 /joint_targets 충돌 방지를 위한 경고 및 확인 프롬프트."""
    print("=" * 68)
    print(f"[경고] 이 도구는 '{joint_target_topic}' 토픽에 직접 그리퍼 열림/닫힘 명령을 발행합니다.")
    print("       policy_runner.py 가 동시에 실행 중이면 명령 충돌로 위험합니다!")
    print("       반드시 policy_runner.py 를 종료(Ctrl+C)한 뒤 진행하세요.")
    print("=" * 68)
    if auto_yes:
        return True
    ans = input("policy_runner.py 종료 확인 완료 시 Enter (중단: n): ").strip().lower()
    return ans not in ("n", "no", "q", "quit")


def _simulate_gripper_close(
    q_start_pol: float,
    q_stop_pol: float,
    close_duration_s: float,
    total_s: float = 2.5,
    dt: float = 0.05,
) -> tuple[np.ndarray, np.ndarray]:
    """--selftest 용 선형-포화 그리퍼 닫힘 응답 생성기."""
    n = int(round(total_s / dt))
    t_rel = np.arange(n, dtype=float) * dt
    rate = (q_start_pol - q_stop_pol) / max(close_duration_s, dt)
    q_pol = np.maximum(q_stop_pol, q_start_pol - rate * t_rel)
    return t_rel, q_pol


def run_selftest() -> int:
    """ROS 없이 합성(empty/cube) 및 1일차 trial1 실제 닫힘 로그로 타이밍 분석을 검증한다."""
    rcfg, run_cfg = load_configs(ROOT / "real/config/real.yaml")
    rn = rcfg["runner"]
    dt = 1.0 / float(rn["rate_hz"])
    grip_off = float(rn["gripper_offset_rad"])
    hold_q = rn.get("close_hold_q_rad", 0.20)
    hold_max = float(rn.get("close_hold_max_s", 1.3))
    hold_stall = float(rn.get("close_hold_stall_s", 0.25))
    grasp_det = float(run_cfg["robot"]["grasp_detect_rad"])

    # 1) 합성 empty(1.2s -> -0.085) & cube(0.8s -> +0.175) CSV 검증
    with tempfile.TemporaryDirectory() as td:
        csv_p = Path(td) / "grip_test.csv"
        t_e, q_e = _simulate_gripper_close(0.55, -0.085, close_duration_s=1.2, total_s=2.5, dt=dt)
        t_c, q_c = _simulate_gripper_close(0.55, 0.175, close_duration_s=0.8, total_s=2.5, dt=dt)
        with csv_p.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(LEGACY_GRIPPER_CSV_COLUMNS)       # 12/09 이전 형식 호환 시험
            for t_v, qp_v in zip(t_e, q_e):
                w.writerow([round(float(t_v), 4), "empty", -0.10, round(float(qp_v), 5), round(float(qp_v + grip_off), 5)])
            for t_v, qp_v in zip(t_c, q_c):
                w.writerow([round(float(t_v), 4), "cube", -0.10, round(float(qp_v), 5), round(float(qp_v + grip_off), 5)])

        summary = analyze_gripper_csv(
            csv_p,
            dt=dt,
            close_hold_q_rad=hold_q,
            close_hold_max_s=hold_max,
            close_hold_stall_s=hold_stall,
            grasp_detect_rad=grasp_det,
        )
        # 90% of 1.2 s = 1.08 s
        assert summary["close_time_s"] is not None and abs(summary["close_time_s"] - 1.08) < 0.06, summary
        assert summary["grasp_detect_valid"] is True, summary
        em = summary["modes"]["empty"]
        cm = summary["modes"]["cube"]
        assert abs(em["physical_stop_time_s"] - 1.2) < 0.10, em
        assert abs(cm["physical_stop_time_s"] - 0.8) < 0.10, cm
        assert em["stall_detect_time_s"] is not None and cm["stall_detect_time_s"] is not None

    # 2) 1일차 실물 로그(trial1.csv) 실제 빈 닫힘 구간으로 교차 검증
    trial1 = ROOT / "logs/real/20261130_214814_trial1.csv"
    rows = list(csv.DictReader(trial1.open(encoding="utf-8")))
    close_rows = [r for r in rows if float(r["t"]) >= 6.24 and float(r["t"]) <= 9.0]
    t_real = [float(r["t"]) - float(close_rows[0]["t"]) for r in close_rows]
    q_real = [float(r["q_gripper"]) for r in close_rows]
    real_res = analyze_gripper_segment(
        t_real,
        q_real,
        q_raw=[q + grip_off for q in q_real],
        dt=dt,
        close_hold_q_rad=hold_q,
        close_hold_max_s=hold_max,
        close_hold_stall_s=hold_stall,
        grasp_detect_rad=grasp_det,
    )
    assert real_res["close_time_s"] is not None and 0.9 <= real_res["close_time_s"] <= 1.4, real_res
    assert abs(real_res["q_final_pol"] - (-0.0838)) < 0.01, real_res

    print(
        f"SELFTEST PASS gripper_timing: syn_empty_90={summary['close_time_s']}s, "
        f"syn_cube_stop={cm['physical_stop_time_s']}s, "
        f"day1_real_90={real_res['close_time_s']}s, day1_final={real_res['q_final_pol']:+.4f}rad"
    )
    return 0


def main() -> None:
    ap = argparse.ArgumentParser(description="그리퍼 닫힘 응답 시간 및 stall 감지 검증 도구")
    ap.add_argument("--config", default=str(ROOT / "real/config/real.yaml"))
    ap.add_argument("--mode", choices=("empty", "cube", "both"), default="both", help="시험 조건")
    ap.add_argument("--duration", type=float, default=3.0, help="조건당 닫힘 응답 기록 시간 [s]")
    ap.add_argument("--open-wait", type=float, default=1.5, help="열림 자세 복귀 대기 시간 [s]")
    ap.add_argument("--out", default=None, help="출력 CSV 경로 (기본 logs/real/gripper_timing_<ts>.csv)")
    ap.add_argument("--yes", action="store_true", help="확인 프롬프트 자동 승인")
    ap.add_argument("--analyze", default=None, help="기존 CSV 분석만 수행")
    ap.add_argument("--selftest", action="store_true", help="ROS 없이 오프라인 자체 시험 실행")
    args, ros_args = ap.parse_known_args()

    if args.selftest:
        raise SystemExit(run_selftest())

    rcfg, run_cfg = load_configs(args.config)
    rn = rcfg["runner"]
    ros = rcfg["ros"]
    dt = 1.0 / float(rn["rate_hz"])
    hold_q = rn.get("close_hold_q_rad", 0.20)
    hold_max = float(rn.get("close_hold_max_s", 1.3))
    hold_stall = float(rn.get("close_hold_stall_s", 0.25))
    grasp_det = float(run_cfg["robot"]["grasp_detect_rad"])

    if args.analyze:
        summary = analyze_gripper_csv(
            args.analyze,
            dt=dt,
            close_hold_q_rad=hold_q,
            close_hold_max_s=hold_max,
            close_hold_stall_s=hold_stall,
            grasp_detect_rad=grasp_det,
        )
        print(yaml.safe_dump(summary, sort_keys=False, allow_unicode=True))
        return

    kin = build_kinematics(run_cfg)
    grip_open = float(run_cfg["robot"]["gripper_open_rad"])
    grip_closed = float(run_cfg["robot"]["gripper_closed_rad"])
    modes = ["empty", "cube"] if args.mode == "both" else [args.mode]

    if not confirm_no_concurrent_runner(ros["joint_target_topic"], auto_yes=args.yes):
        print("사용자 요청으로 중단했습니다.")
        return

    log_dir = ROOT / rn["log_dir"]
    log_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_csv = Path(args.out) if args.out else log_dir / f"gripper_timing_{stamp}.csv"
    out_yaml = out_csv.with_suffix(".yaml")

    import rclpy
    from rclpy.node import Node
    from sensor_msgs.msg import JointState

    class GripperTimingNode(Node):
        def __init__(self) -> None:
            super().__init__("gripper_timing")
            self.pub = self.create_publisher(JointState, ros["joint_target_topic"], 10)
            self.create_subscription(JointState, ros["joint_state_topic"], self.on_joint, 10)
            self.q_pol: np.ndarray | None = None
            self.q_raw: np.ndarray | None = None
            self.q_time = 0.0
            self.q_stamp = float("nan")
            self.grip_off = float(rn.get("gripper_offset_rad", 0.0))
            self.grip_boost = float(rn.get("gripper_open_boost_rad", 0.0))
            self.max_jump = float(rn["max_target_jump_rad"])

        def on_joint(self, msg: JointState) -> None:
            pos = dict(zip(msg.name, msg.position))
            if all(n in pos for n in JOINT_NAMES):
                q_r = np.array([pos[n] for n in JOINT_NAMES], dtype=float)
                self.q_raw = q_r
                self.q_pol = raw_to_policy_q(q_r, self.grip_off)
                self.q_time = time.monotonic()
                self.q_stamp = header_stamp(msg)

        def send_pol(self, q_pol: np.ndarray, step_limit: float | None = None) -> None:
            lim = self.max_jump if step_limit is None else float(step_limit)
            q_raw = policy_to_raw_q(
                q_pol,
                kin.ranges,
                gripper_offset_rad=self.grip_off,
                gripper_open_boost_rad=self.grip_boost,
                q_meas_pol=self.q_pol,
                step_limit=lim,
            )
            m = JointState()
            m.header.stamp = self.get_clock().now().to_msg()
            m.name = list(JOINT_NAMES)
            m.position = [float(v) for v in q_raw]
            self.pub.publish(m)

        def hold_current(self) -> None:
            if self.q_pol is not None:
                self.send_pol(self.q_pol, step_limit=self.max_jump)

    rclpy.init(args=ros_args)
    node = GripperTimingNode()
    recorded_rows: list[list] = []

    try:
        wait_end = time.monotonic() + 3.0
        while rclpy.ok() and time.monotonic() < wait_end:
            spin_drain(node, timeout_sec=0.05)
            if node.q_pol is not None and time.monotonic() + 2.5 < wait_end:
                break
        if node.count_publishers(ros["joint_target_topic"]) > 1:
            raise RuntimeError(
                f"다른 노드가 '{ros['joint_target_topic']}' 를 발행 중입니다. policy_runner.py 를 먼저 종료하세요."
            )
        if node.q_pol is None or time.monotonic() - node.q_time > float(rn["joint_timeout_s"]):
            raise RuntimeError(f"{ros['joint_state_topic']} 수신 실패. Jetson arm_io 상태를 확인하세요.")

        q_arm_hold = node.q_pol[:5].copy()
        open_ticks = max(5, int(round(float(args.open_wait) / dt)))
        close_ticks = max(10, int(round(float(args.duration) / dt)))

        for mode_name in modes:
            # 1) 그리퍼 열림 이동
            q_open_cmd = np.concatenate([q_arm_hold, [grip_open]])
            node.get_logger().info(f"[{mode_name}] 그리퍼 열림 자세({grip_open:.2f} rad)로 이동...")
            for _ in range(open_ticks):
                t_s = time.monotonic()
                spin_drain(node, timeout_sec=0.01)
                if time.monotonic() - node.q_time > float(rn["joint_timeout_s"]):
                    raise RuntimeError("열림 이동 중 joint_states 타임아웃")
                node.send_pol(q_open_cmd)
                rem = dt - (time.monotonic() - t_s)
                if rem > 0:
                    time.sleep(rem)

            # 2) 조건별 준비 안내 (cube 모드는 시작 전 큐브 위치 준비 후 Enter, 시험 중 개입 금지)
            if mode_name == "cube" and not args.yes:
                print("\n[준비] 25 mm 큐브를 열린 손가락 사이에 가볍게 받쳐 대고 Enter 를 누르세요.")
                print("       닫힘 명령 시작 후에는 큐브를 잡히도록 두고 손으로 추가 힘을 주거나 개입하지 마세요.")
                input("준비 완료 시 Enter: ")
                spin_drain(node, timeout_sec=0.02)

            # 3) 닫힘 명령 및 응답 기록
            q_close_cmd = np.concatenate([q_arm_hold, [grip_closed]])
            node.get_logger().info(f"[{mode_name}] 닫힘 명령({grip_closed:.2f} rad) 기록 시작 ({args.duration:.1f}s)...")
            t_m0 = time.monotonic()
            for _ in range(close_ticks):
                t_s = time.monotonic()
                spin_drain(node, timeout_sec=0.01)
                now = time.monotonic()
                if now - node.q_time > float(rn["joint_timeout_s"]):
                    raise RuntimeError("닫힘 기록 중 joint_states 타임아웃")
                node.send_pol(q_close_cmd)
                recorded_rows.append([
                    round(now - t_m0, 4),
                    mode_name,
                    round(grip_closed, 4),
                    round(float(node.q_pol[GRIPPER_INDEX]), 5),
                    round(float(node.q_raw[GRIPPER_INDEX]), 5),
                    f"{node.q_stamp:.6f}",
                ])
                rem = dt - (time.monotonic() - t_s)
                if rem > 0:
                    time.sleep(rem)

        # 시험 완료 후 안전하게 다시 열림
        node.send_pol(np.concatenate([q_arm_hold, [grip_open]]))

    except KeyboardInterrupt:
        node.get_logger().warn("Ctrl+C 감지: 현재 자세를 유지하고 종료합니다.")
    finally:
        node.hold_current()
        if recorded_rows:
            with out_csv.open("w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(GRIPPER_CSV_COLUMNS)
                w.writerows(recorded_rows)
            summary = analyze_gripper_csv(
                out_csv,
                dt=dt,
                close_hold_q_rad=hold_q,
                close_hold_max_s=hold_max,
                close_hold_stall_s=hold_stall,
                grasp_detect_rad=grasp_det,
            )
            out_yaml.write_text(yaml.safe_dump(summary, sort_keys=False, allow_unicode=True), encoding="utf-8")
            print(f"\n저장 완료: {out_csv} ({len(recorded_rows)} rows)")
            print(f"요약 YAML: {out_yaml}")
            print(yaml.safe_dump(summary, sort_keys=False, allow_unicode=True))
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
