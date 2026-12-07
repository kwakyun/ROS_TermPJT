"""실습실 3분 FK-카메라 교차 보정 도구 (PC, ROS 2 + 오프라인 --selftest).

체커보드 기준점 또는 작업판 기준 좌표 (x, y) 위로 그리퍼를 안전하게 이동시켜
1) FK/서보 영점 오차(특히 shoulder_pan zero_offset_rad)와
2) 카메라 /cube_obs 위치 편향(detector.xy_offset_m)
을 동시에 측정·추정한다.

실행:
  python3 -m tools.calibrate_fk_offset --config real/config/real.yaml --move-ready
  python3 -m tools.calibrate_fk_offset --selftest
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Sequence

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pickplace.controller import ready_pose  # noqa: E402
from pickplace.kinematics import GRIPPER_INDEX, JOINT_NAMES, ROLL_INDEX, ArmKinematics, wrap_pi  # noqa: E402
from tools.lab_occlusion_map import (  # noqa: E402
    build_kinematics,
    is_near_ready,
    load_configs,
    policy_to_raw_q,
    raw_to_policy_q,
)

DEFAULT_POINTS: list[tuple[float, float]] = [(0.270, 0.000), (0.300, 0.000), (0.390, 0.000)]
# models/robot.xml 기준 base -> shoulder 관절 회전축 (x, y) [m].
# 이 모델에서 shoulder_pan(+q[0])은 world -Z 방향(위에서 볼 때 시계방향, dy/dq0 < 0)으로 회전한다.
SHOULDER_PAN_ORIGIN_XY: tuple[float, float] = (0.0388353, 0.0)


def compute_transit_z(z_m: float) -> float:
    """수평 이동 시 바닥/큐브 충돌을 피하기 위한 상승 경유 고도 [m]."""
    return max(float(z_m) + 0.04, 0.065)


def parse_points_arg(raw_points: Sequence[str] | None) -> list[tuple[float, float]]:
    """CLI '--points x,y ...' 인자를 [(x, y), ...] 목록으로 파싱한다."""
    if not raw_points:
        return list(DEFAULT_POINTS)
    pts: list[tuple[float, float]] = []
    for token in raw_points:
        parts = [p.strip() for p in str(token).split(",")]
        if len(parts) != 2:
            raise ValueError(f"Invalid --points entry '{token}': expected 'x,y'")
        pts.append((float(parts[0]), float(parts[1])))
    return pts


def resolve_default_roll(rcfg: dict, run_cfg: dict, q_ready: Sequence[float]) -> float:
    """run_config.yaml 의 ready 자세 roll 에 real.yaml grasp_roll_offset_rad 오프셋을 더한 기본 roll 을 반환한다."""
    rn = rcfg.get("runner") or {}
    rrp = rn.get("runner_ready_pose")
    if isinstance(rrp, dict) and rrp.get("wrist_roll") is not None:
        base_roll = float(rrp["wrist_roll"])
    elif isinstance(rrp, Sequence) and not isinstance(rrp, (str, bytes)) and len(rrp) > ROLL_INDEX:
        base_roll = float(rrp[ROLL_INDEX])
    elif len(q_ready) > ROLL_INDEX:
        base_roll = float(q_ready[ROLL_INDEX])
    else:
        base_roll = float((run_cfg.get("robot") or {}).get("ready_wrist_roll_rad", 0.0))
    return base_roll + float(rn.get("grasp_roll_offset_rad", 0.0) or 0.0)


def plan_calibration_targets(
    kin: ArmKinematics,
    q_ready: Sequence[float],
    points_xy: Sequence[Sequence[float]],
    z_m: float = 0.025,
    roll_rad: float | None = None,
) -> list[tuple[tuple[float, float], np.ndarray, float]]:
    """각 기준점 (x, y)에 대해 그리퍼 열림·지정 roll 을 유지한 IK 목표 관절각을 계산한다."""
    q_seed = np.asarray(q_ready, dtype=float).copy()
    if roll_rad is not None:
        q_seed[ROLL_INDEX] = float(roll_rad)
    grip_open = float(q_ready[GRIPPER_INDEX])

    planned: list[tuple[tuple[float, float], np.ndarray, float]] = []
    for pt in points_xy:
        x, y = float(pt[0]), float(pt[1])
        q_tgt, ik_err = kin.solve(q_seed, [x, y, float(z_m)])
        q_tgt = np.asarray(q_tgt, dtype=float).copy()
        q_tgt[GRIPPER_INDEX] = grip_open
        planned.append(((x, y), q_tgt, float(ik_err)))
    return planned


def _rotate_around_pan_origin(xy: Sequence[float], ccw_angle_rad: float) -> np.ndarray:
    """shoulder_pan 회전축 기준으로 2D 점을 반시계(ccw_angle_rad) 회전한다."""
    xs, ys = SHOULDER_PAN_ORIGIN_XY
    dx = float(xy[0]) - xs
    dy = float(xy[1]) - ys
    c = math.cos(ccw_angle_rad)
    s = math.sin(ccw_angle_rad)
    return np.array([xs + c * dx - s * dy, ys + s * dx + c * dy], dtype=float)


def fit_fk_camera_offsets(records: Sequence[dict]) -> dict:
    """실측 (ref_xy, jaw_err_xy, cam_xy) 레코드에서 shoulder_pan·카메라 보정량을 추정한다."""
    xs, ys = SHOULDER_PAN_ORIGIN_XY
    jaw_refs: list[np.ndarray] = []
    jaw_errs: list[np.ndarray] = []
    pan_deltas: list[float] = []
    cam_errs: list[np.ndarray] = []

    for rec in records:
        ref = np.asarray(rec["ref_xy"], dtype=float)[:2]

        if rec.get("jaw_err_xy") is not None:
            jerr = np.asarray(rec["jaw_err_xy"], dtype=float)[:2]
            actual = ref + jerr
            r_ref = math.hypot(float(ref[0]) - xs, float(ref[1]) - ys)
            r_act = math.hypot(float(actual[0]) - xs, float(actual[1]) - ys)
            if r_ref > 1e-6 and r_act > 1e-6:
                d_theta = wrap_pi(
                    math.atan2(float(actual[1]) - ys, float(actual[0]) - xs)
                    - math.atan2(float(ref[1]) - ys, float(ref[0]) - xs)
                )
                # robot.xml 에서 shoulder_pan +q[0] 은 world -Z 회전(dy/dq0 < 0).
                # 실제 조가 +d_theta(CCW) 치우쳤다면 실제 관절각 q_actual = q_cmd - d_theta.
                # hardware_interface.py (sign=1): tick_to_rad = shifted + zero_offset_rad,
                # rad_to_tick = shifted(q - zero_offset_rad) 이므로
                # zero_offset_rad 를 delta_q_pan = -d_theta 만큼 더하면 정정된다.
                pan_deltas.append(float(-d_theta))
            jaw_refs.append(ref)
            jaw_errs.append(jerr)

        if rec.get("cam_xy") is not None:
            cam = np.asarray(rec["cam_xy"], dtype=float)[:2]
            cam_errs.append(cam - ref)

    n_jaw = len(jaw_errs)
    n_cam = len(cam_errs)

    if n_jaw > 0:
        j_arr = np.asarray(jaw_errs, dtype=float)
        mean_jaw = np.mean(j_arr, axis=0)
        mean_jaw_err_xy = [round(float(mean_jaw[0]), 6), round(float(mean_jaw[1]), 6)]
        jaw_rms_before = float(math.sqrt(float(np.mean(np.sum(j_arr ** 2, axis=1)))))
        rec_pan_delta = float(np.mean(pan_deltas)) if pan_deltas else 0.0
        # zero_offset_rad 에 +rec_pan_delta 를 반영하면 물리 회전은 CCW 로 +rec_pan_delta 만큼 보정됨
        after_errs = [
            _rotate_around_pan_origin(ref + err, rec_pan_delta) - ref
            for ref, err in zip(jaw_refs, jaw_errs)
        ]
        a_arr = np.asarray(after_errs, dtype=float)
        jaw_rms_after = float(math.sqrt(float(np.mean(np.sum(a_arr ** 2, axis=1)))))
    else:
        mean_jaw_err_xy = None
        jaw_rms_before = None
        jaw_rms_after = None
        rec_pan_delta = None

    if n_cam > 0:
        c_arr = np.asarray(cam_errs, dtype=float)
        mean_cam = np.mean(c_arr, axis=0)
        mean_cam_err_xy = [round(float(mean_cam[0]), 6), round(float(mean_cam[1]), 6)]
        rec_det_off = [round(float(-mean_cam[0]), 6), round(float(-mean_cam[1]), 6)]
        cam_rms_before = float(math.sqrt(float(np.mean(np.sum(c_arr ** 2, axis=1)))))
        c_after = c_arr + np.array([-mean_cam[0], -mean_cam[1]], dtype=float)
        cam_rms_after = float(math.sqrt(float(np.mean(np.sum(c_after ** 2, axis=1)))))
    else:
        mean_cam_err_xy = None
        rec_det_off = None
        cam_rms_before = None
        cam_rms_after = None

    return {
        "n_records": int(len(records)),
        "n_jaw_samples": int(n_jaw),
        "n_cam_samples": int(n_cam),
        "pan_origin_xy_m": [float(xs), float(ys)],
        "mean_jaw_err_xy_m": mean_jaw_err_xy,
        "recommended_shoulder_pan_zero_offset_delta_rad": (
            round(rec_pan_delta, 6) if rec_pan_delta is not None else None
        ),
        "jaw_rms_before_m": round(jaw_rms_before, 6) if jaw_rms_before is not None else None,
        "jaw_rms_after_m": round(jaw_rms_after, 6) if jaw_rms_after is not None else None,
        "mean_cam_err_xy_m": mean_cam_err_xy,
        "recommended_detector_xy_offset_m": rec_det_off,
        "cam_rms_before_m": round(cam_rms_before, 6) if cam_rms_before is not None else None,
        "cam_rms_after_m": round(cam_rms_after, 6) if cam_rms_after is not None else None,
        "interpretation": (
            "jaw_err_xy = actual_jaw_xy - ref_xy; delta_pan > 0 means physical shoulder_pan stood "
            "+delta rad ahead of reported angle (jaw landed -y in front workspace), so ADD delta to "
            "joints.yaml zero_offset_rad.shoulder_pan. detector.xy_offset_m uses opposite sign of cam_err."
        ),
    }


def confirm_fk_cal_safety(joint_target_topic: str, auto_yes: bool = False) -> bool:
    """policy_runner.py 와의 /joint_targets 충돌 방지를 위한 경고 및 확인 프롬프트."""
    print("=" * 68)
    print(f"[경고] 이 도구는 '{joint_target_topic}' 토픽에 직접 목표 관절각을 발행합니다.")
    print("       policy_runner.py 가 동시에 실행 중이면 명령 충돌로 위험합니다!")
    print("       반드시 policy_runner.py 를 종료(Ctrl+C)하고 작업판 위 장애물을 치운 뒤 진행하세요.")
    print("=" * 68)
    if auto_yes:
        return True
    ans = input("policy_runner.py 종료 및 안전 확인 완료 시 Enter (중단: n): ").strip().lower()
    return ans not in ("n", "no", "q", "quit")


def _prompt_jaw_offset_m(ref_xy: tuple[float, float]) -> list[float] | None:
    """사용자로부터 육안 조 오프셋(dx_mm dy_mm)을 입력받아 [dx_m, dy_m] 또는 None(스킵)을 반환한다."""
    while True:
        raw = input(
            f"  [육안 측정] 기준점 ({ref_xy[0]:.3f}, {ref_xy[1]:.3f}) 대비 조 오차 'dx_mm dy_mm' "
            "(실제조-기준점, 정확=Enter[0 0], 건너뛰기=s): "
        ).strip()
        if raw == "":
            return [0.0, 0.0]
        if raw.lower() in ("s", "skip"):
            return None
        parts = raw.replace(",", " ").split()
        if len(parts) == 2:
            try:
                return [float(parts[0]) / 1000.0, float(parts[1]) / 1000.0]
            except ValueError:
                pass
        print("  입력 형식 오류: 예) '-2.5 4.0' 또는 Enter 또는 's'")


def run_selftest() -> int:
    """ROS 없이 IK 계획·다중 roll·FK/카메라 오프셋 추정·YAML 직렬화를 오프라인 검증한다."""
    rcfg, run_cfg = load_configs(ROOT / "real/config/real.yaml")
    kin = build_kinematics(run_cfg)
    q_ready = ready_pose(run_cfg, kin)
    grip_open = float(q_ready[GRIPPER_INDEX])

    # 1) roll=None(0.0), +1.5708, -1.5708 에서 DEFAULT_POINTS 목표 및 상승 경유 IK 검증
    transit_z = compute_transit_z(0.025)
    assert abs(transit_z - 0.065) < 1e-9
    for roll in (None, 1.5708, -1.5708):
        targets = plan_calibration_targets(kin, q_ready, DEFAULT_POINTS, z_m=0.025, roll_rad=roll)
        transits = plan_calibration_targets(kin, q_ready, DEFAULT_POINTS, z_m=transit_z, roll_rad=roll)
        assert len(targets) == len(DEFAULT_POINTS) and len(transits) == len(DEFAULT_POINTS)
        expected_roll = float(q_ready[ROLL_INDEX]) if roll is None else float(roll)
        for (xy, q_t, err_t), (_, q_tr, err_tr) in zip(targets, transits):
            assert err_t < 0.002, f"target IK error too large at {xy} roll={roll}: {err_t}"
            assert err_tr < 0.002, f"transit IK error too large at {xy} roll={roll}: {err_tr}"
            assert abs(float(q_t[GRIPPER_INDEX]) - grip_open) < 1e-9, "gripper must stay open"
            assert abs(float(q_t[ROLL_INDEX]) - expected_roll) < 1e-9, "roll mismatch"
            assert float(kin.fk(q_tr)["grasp_point"][2]) >= 0.060

    # 2) 실제 kin.fk 로 합성 shoulder_pan +0.02 rad 오차 + 카메라 편향 (+0.004, -0.002) 생성 후 복원 검증
    pan_bias = 0.02
    cam_bias = np.array([0.004, -0.002], dtype=float)
    syn_records: list[dict] = []
    targets0 = plan_calibration_targets(kin, q_ready, DEFAULT_POINTS, z_m=0.025, roll_rad=None)
    for (x, y), q_tgt, _ in targets0:
        gp_ref = kin.fk(q_tgt)["grasp_point"][:2]
        q_actual = q_tgt.copy()
        q_actual[0] += pan_bias
        gp_actual = kin.fk(q_actual)["grasp_point"][:2]
        jaw_err = gp_actual - gp_ref
        cam_xy = np.array([x, y], dtype=float) + cam_bias
        syn_records.append(
            {
                "ref_xy": [x, y],
                "jaw_err_xy": [float(jaw_err[0]), float(jaw_err[1])],
                "cam_xy": [float(cam_xy[0]), float(cam_xy[1])],
            }
        )

    summary = fit_fk_camera_offsets(syn_records)
    pan_est = summary["recommended_shoulder_pan_zero_offset_delta_rad"]
    assert pan_est is not None and abs(pan_est - pan_bias) < 1e-3, (
        f"shoulder_pan offset recovery failed: got {pan_est}, expected {pan_bias}"
    )
    assert summary["jaw_rms_after_m"] < 1e-4 < summary["jaw_rms_before_m"]

    det_off = summary["recommended_detector_xy_offset_m"]
    assert det_off is not None
    assert abs(det_off[0] - (-cam_bias[0])) < 1e-5 and abs(det_off[1] - (-cam_bias[1])) < 1e-5, (
        f"detector xy_offset_m recovery failed: got {det_off}"
    )
    assert summary["cam_rms_after_m"] < 1e-6 < summary["cam_rms_before_m"]

    # 3) YAML 왕복 직렬화 및 CLI 포인트 파싱 검증
    dumped = yaml.safe_dump(summary, sort_keys=False, allow_unicode=True)
    reloaded = yaml.safe_load(dumped)
    assert reloaded["recommended_shoulder_pan_zero_offset_delta_rad"] == pan_est
    assert parse_points_arg(["0.27,0.0", "0.35,-0.02"]) == [(0.27, 0.0), (0.35, -0.02)]
    expected_roll = float(q_ready[ROLL_INDEX]) + float(rcfg["runner"].get("grasp_roll_offset_rad", 0.0) or 0.0)
    assert math.isclose(resolve_default_roll(rcfg, run_cfg, q_ready), expected_roll, abs_tol=1e-9)

    print(
        f"SELFTEST PASS calibrate_fk_offset: pan_est={pan_est:+.5f}rad "
        f"(jaw_rms {summary['jaw_rms_before_m']*1000:.2f}->{summary['jaw_rms_after_m']*1000:.2f}mm), "
        f"det_off={det_off}"
    )
    return 0


def _print_copy_paste_snippets(summary: dict, rcfg: dict) -> None:
    """joints.yaml / real.yaml 에 바로 붙여넣을 수 있는 요약 스니펫을 출력한다."""
    cur_off = [float(v) for v in (rcfg.get("detector") or {}).get("xy_offset_m", [0.0, 0.0])]
    pan_delta = summary.get("recommended_shoulder_pan_zero_offset_delta_rad")
    det_delta = summary.get("recommended_detector_xy_offset_m")

    print("\n" + "=" * 68)
    print("보정 결과 요약 (YAML 복사-붙여넣기용)")
    print("=" * 68)
    if pan_delta is not None:
        print("# jetson_ws/src/termproject_hw/config/joints.yaml (기존 zero_offset_rad.shoulder_pan 에 아래 delta 를 더하세요)")
        print("zero_offset_rad:")
        print(f"  shoulder_pan: {pan_delta:+.5f}  # delta (기존값이 0.0 이면 그대로 입력)")
    if det_delta is not None:
        new_off = [round(cur_off[0] + float(det_delta[0]), 5), round(cur_off[1] + float(det_delta[1]), 5)]
        print("# real/config/real.yaml (기존 xy_offset_m 에 delta 를 반영한 총합)")
        print("detector:")
        print(f"  xy_offset_m: [{new_off[0]:.5f}, {new_off[1]:.5f}]  # delta={det_delta}, prev={cur_off}")
    print("=" * 68)


def main() -> None:
    ap = argparse.ArgumentParser(description="실습실 3분 FK-카메라 교차 보정 도구")
    ap.add_argument("--config", default=str(ROOT / "real/config/real.yaml"))
    ap.add_argument("--z", type=float, default=0.025, help="측정 목표 grasp_point z [m] (기본 0.025)")
    ap.add_argument("--roll", type=float, default=None, help="측정 wrist_roll [rad] (기본 real.yaml/ready 값)")
    ap.add_argument("--points", nargs="+", default=None, help="측정 좌표 목록 'x,y' (기본 0.27,0 0.30,0 0.39,0)")
    ap.add_argument("--ready-tol", type=float, default=0.08, help="시작 전 ready 자세 허용 오차 [rad]")
    ap.add_argument("--move-ready", action="store_true", help="시작 전 ready 자세까지 안전 램프로 자동 이동")
    ap.add_argument("--rate", type=float, default=20.0, help="명령 발행 주기 [Hz] (기본 20.0)")
    ap.add_argument("--yes", action="store_true", help="확인 프롬프트 자동 승인")
    ap.add_argument("--out", default=None, help="출력 YAML 경로 (기본 logs/real/fk_cal_<ts>.yaml)")
    ap.add_argument("--selftest", action="store_true", help="ROS 없이 오프라인 자체 시험 실행")
    args, ros_args = ap.parse_known_args()

    if args.selftest:
        raise SystemExit(run_selftest())

    rcfg, run_cfg = load_configs(args.config)
    rn = rcfg["runner"]
    ros = rcfg["ros"]
    kin = build_kinematics(run_cfg)
    q_ready = ready_pose(run_cfg, kin)
    grip_open = float(q_ready[GRIPPER_INDEX])

    points_xy = parse_points_arg(args.points)
    roll_rad = float(args.roll) if args.roll is not None else resolve_default_roll(rcfg, run_cfg, q_ready)
    transit_z = compute_transit_z(float(args.z))

    transit_plans = plan_calibration_targets(kin, q_ready, points_xy, z_m=transit_z, roll_rad=roll_rad)
    target_plans = plan_calibration_targets(kin, q_ready, points_xy, z_m=float(args.z), roll_rad=roll_rad)

    for (xy, _, err_tg), (_, _, err_tr) in zip(target_plans, transit_plans):
        if err_tg > 0.01 or err_tr > 0.01:
            raise SystemExit(f"IK 오차 과다 {xy}: target={err_tg:.4f}m, transit={err_tr:.4f}m")

    if not confirm_fk_cal_safety(ros["joint_target_topic"], auto_yes=args.yes):
        print("사용자 요청으로 중단했습니다.")
        return

    log_dir = ROOT / rn["log_dir"]
    log_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_yaml = Path(args.out) if args.out else log_dir / f"fk_cal_{stamp}.yaml"

    import rclpy
    from rclpy.node import Node
    from sensor_msgs.msg import JointState
    from std_msgs.msg import Float64MultiArray

    class FkOffsetCalibratorNode(Node):
        def __init__(self) -> None:
            super().__init__("calibrate_fk_offset")
            self.pub = self.create_publisher(JointState, ros["joint_target_topic"], 10)
            self.create_subscription(JointState, ros["joint_state_topic"], self.on_joint, 10)
            self.create_subscription(Float64MultiArray, ros["cube_topic"], self.on_cube, 10)
            self.q_pol: np.ndarray | None = None
            self.q_time = 0.0
            self.cube_xy: np.ndarray | None = None
            self.cube_time = 0.0
            self.cube_seq = 0
            self.grip_off = float(rn.get("gripper_offset_rad", 0.0))
            self.grip_boost = float(rn.get("gripper_open_boost_rad", 0.0))
            self.max_jump = float(rn["max_target_jump_rad"])
            self.ready_step = float(rn.get("ready_step_rad", 0.15))

        def on_joint(self, msg: JointState) -> None:
            pos = dict(zip(msg.name, msg.position))
            if all(n in pos for n in JOINT_NAMES):
                self.q_pol = raw_to_policy_q([pos[n] for n in JOINT_NAMES], self.grip_off)
                self.q_time = time.monotonic()

        def on_cube(self, msg: Float64MultiArray) -> None:
            x, y, _yaw, valid = msg.data[:4]
            if valid > 0.5:
                self.cube_xy = np.array([float(x), float(y)], dtype=float)
                self.cube_time = time.monotonic()
                self.cube_seq += 1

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
    node = FkOffsetCalibratorNode()
    rate_hz = float(args.rate)
    if rate_hz <= 0.0:
        raise SystemExit("--rate must be positive")
    dt = 1.0 / rate_hz
    joint_timeout = float(rn["joint_timeout_s"])
    cube_timeout = float(rn["cube_timeout_s"])
    records: list[dict] = []

    def move_smooth(q_goal: np.ndarray, tol_rad: float = 0.03, label: str = "target") -> None:
        assert node.q_pol is not None
        diff = float(np.max(np.abs(node.q_pol[:5] - q_goal[:5])))
        timeout_s = max(8.0, diff / 0.15 + 3.0)
        t0 = time.monotonic()
        while rclpy.ok() and time.monotonic() - t0 < timeout_s:
            rclpy.spin_once(node, timeout_sec=0.02)
            if time.monotonic() - node.q_time > joint_timeout:
                raise RuntimeError(f"{label} 이동 중 joint_states 타임아웃")
            q_cmd = q_goal.copy()
            q_cmd[GRIPPER_INDEX] = grip_open
            node.send_pol(q_cmd, step_limit=node.ready_step)
            if float(np.max(np.abs(node.q_pol[:5] - q_goal[:5]))) <= tol_rad:
                return
            time.sleep(dt)
        rem = float(np.max(np.abs(node.q_pol[:5] - q_goal[:5])))
        if rem > max(tol_rad * 2.0, 0.06):
            raise RuntimeError(f"{label} 도달 실패 (남은 오차 {rem:.3f} rad)")

    def sample_cube_obs(q_hold: np.ndarray, n_samples: int = 10, max_wait_s: float = 2.0) -> list[float] | None:
        for _ in range(5):
            rclpy.spin_once(node, timeout_sec=0.01)
        last_seq = node.cube_seq
        samples: list[np.ndarray] = []
        t0 = time.monotonic()
        while rclpy.ok() and len(samples) < n_samples and (time.monotonic() - t0) < max_wait_s:
            rclpy.spin_once(node, timeout_sec=0.02)
            now = time.monotonic()
            if now - node.q_time > joint_timeout:
                raise RuntimeError("카메라 샘플링 중 joint_states 타임아웃")
            node.send_pol(q_hold, step_limit=node.ready_step)
            if node.cube_seq != last_seq and node.cube_xy is not None and (now - node.cube_time) <= cube_timeout:
                last_seq = node.cube_seq
                samples.append(node.cube_xy.copy())
            time.sleep(dt)
        if not samples:
            return None
        mean_xy = np.mean(np.asarray(samples, dtype=float), axis=0)
        return [round(float(mean_xy[0]), 6), round(float(mean_xy[1]), 6)]

    try:
        # 1) 초기 joint_states 수신 대기 및 다른 publisher 충돌 확인
        wait_end = time.monotonic() + 3.0
        while rclpy.ok() and time.monotonic() < wait_end:
            rclpy.spin_once(node, timeout_sec=0.05)
            if node.q_pol is not None and time.monotonic() + 2.5 < wait_end:
                break
        if node.count_publishers(ros["joint_target_topic"]) > 1:
            raise RuntimeError(
                f"다른 노드가 '{ros['joint_target_topic']}' 를 발행 중입니다. policy_runner.py 를 먼저 종료하세요."
            )
        if node.q_pol is None or time.monotonic() - node.q_time > joint_timeout:
            raise RuntimeError(f"{ros['joint_state_topic']} 수신 실패. Jetson arm_io 상태를 확인하세요.")

        # 2) 시작 전 ready 자세 확인 (필요 시 --move-ready 로 안전 램프)
        ok_ready, diff_ready = is_near_ready(node.q_pol, q_ready, tol_rad=float(args.ready_tol))
        if not ok_ready:
            if not args.move_ready:
                raise RuntimeError(
                    f"현재 자세가 ready 와 {diff_ready:.3f} rad 차이납니다 (> {args.ready_tol}). "
                    "ready 로 이동하거나 --move-ready 옵션을 사용하세요."
                )
            node.get_logger().info(f"ready 자세로 안전 이동 중 (오차 {diff_ready:.3f} rad)...")
            move_smooth(q_ready, tol_rad=0.05, label="ready")

        # 3) 포인트별 안전 상승 경유 -> 하강 -> 측정 -> 상승 복귀
        for idx, ((xy, q_tr, _), (_, q_tg, err_tg)) in enumerate(zip(transit_plans, target_plans), start=1):
            print(f"\n[{idx}/{len(target_plans)}] 목표 ({xy[0]:.3f}, {xy[1]:.3f}), z={float(args.z):.3f} m, roll={roll_rad:.3f} rad (IK err={err_tg*1000:.2f} mm)")
            move_smooth(q_tr, tol_rad=0.03, label=f"transit_{idx}")
            move_smooth(q_tg, tol_rad=0.025, label=f"target_{idx}")
            node.send_pol(q_tg, step_limit=node.ready_step)

            cam_ans = input("  큐브가 놓여 있으면 Enter로 /cube_obs (~10샘플) 측정 (없으면 s): ").strip().lower()
            cam_xy: list[float] | None = None
            if cam_ans not in ("s", "skip"):
                cam_xy = sample_cube_obs(q_tg, n_samples=10, max_wait_s=2.0)
                if cam_xy is None:
                    print("  [경고] 신선한 /cube_obs 를 수신하지 못했습니다 (가려짐 또는 미검출).")
                else:
                    print(f"  /cube_obs 평균: ({cam_xy[0]:.4f}, {cam_xy[1]:.4f}) m "
                          f"[err=({(cam_xy[0]-xy[0])*1000:+.1f}, {(cam_xy[1]-xy[1])*1000:+.1f}) mm]")

            jaw_err = _prompt_jaw_offset_m(xy)
            rec: dict = {"ref_xy": [float(xy[0]), float(xy[1])]}
            if jaw_err is not None:
                rec["jaw_err_xy"] = [round(float(jaw_err[0]), 6), round(float(jaw_err[1]), 6)]
            if cam_xy is not None:
                rec["cam_xy"] = cam_xy
            if "jaw_err_xy" in rec or "cam_xy" in rec:
                records.append(rec)

            move_smooth(q_tr, tol_rad=0.03, label=f"lift_{idx}")

        node.get_logger().info("모든 측정 완료: ready 자세로 복귀 중...")
        move_smooth(q_ready, tol_rad=0.05, label="return_ready")
    except KeyboardInterrupt:
        node.get_logger().warn("Ctrl+C 감지: 현재 자세를 유지하고 종료합니다.")
    finally:
        node.hold_current()
        if records:
            summary = fit_fk_camera_offsets(records)
            payload = {
                "timestamp": stamp,
                "z_m": float(args.z),
                "roll_rad": float(roll_rad),
                "records": records,
                "summary": summary,
            }
            out_yaml.write_text(yaml.safe_dump(payload, sort_keys=False, allow_unicode=True), encoding="utf-8")
            print(f"\n저장 완료: {out_yaml}")
            print(yaml.safe_dump(summary, sort_keys=False, allow_unicode=True))
            _print_copy_paste_snippets(summary, rcfg)
        else:
            print("\n저장할 유효 측정 레코드가 없습니다.")
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
