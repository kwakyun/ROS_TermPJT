"""[R0-1] 실습실 가림 지도(Occlusion Map) 실측 도구 (PC, ROS 2).

1일차 trial1 의 접근 궤적(닫힘 전 0~6 s)을 기본 0.5배속으로 /joint_targets 에 재생하면서
고정된 큐브(기본 (0.303, 0.000))에 대한 /cube_obs 와 /real/joint_states 를 CSV로 기록한다.

실행:
  python3 -m tools.lab_occlusion_map --config real/config/real.yaml
  python3 -m tools.lab_occlusion_map --analyze logs/real/occlusion_map_YYYYmmdd_HHMMSS.csv
  python3 -m tools.lab_occlusion_map --selftest
"""
from __future__ import annotations

import argparse
import csv
import math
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

from pickplace.controller import ready_pose  # noqa: E402
from pickplace.env import DEFAULT_MODEL  # noqa: E402
from pickplace.kinematics import GRIPPER_INDEX, JOINT_NAMES, ArmKinematics  # noqa: E402
from tools.servo_step_test import header_stamp, spin_drain  # noqa: E402  (spin_once 적체 방지 단일 구현)

OCCLUSION_CSV_COLUMNS = [
    "t",
    *[f"q_{n}" for n in JOINT_NAMES],
    "cube_visible",
    "cube_x",
    "cube_y",
    "grasp_point_x",
    "grasp_point_y",
    "grasp_point_z",
    "d_horizontal",
]
LEGACY_OCCLUSION_CSV_COLUMNS = OCCLUSION_CSV_COLUMNS
# 12/09 부터 끝에 meas_stamp(그 행 측정의 header.stamp, Jetson 시계) 추가. 기존 열 불변(이름으로 읽음).
# 12/09 이전 CSV 는 측정이 spin_once 큐 적체로 늦게 기록됐을 수 있다 (real/lab/README D6).
OCCLUSION_CSV_COLUMNS = [*LEGACY_OCCLUSION_CSV_COLUMNS, "meas_stamp"]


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


def is_near_ready(q_meas_pol: Sequence[float], q_ready: Sequence[float], tol_rad: float = 0.08) -> tuple[bool, float]:
    """현재 팔 관절(0..4)이 ready 자세와 tol_rad 이내인지 검사한다."""
    diff = float(np.max(np.abs(np.asarray(q_meas_pol, dtype=float)[:5] - np.asarray(q_ready, dtype=float)[:5])))
    return diff <= float(tol_rad), diff


def load_approach_trajectory(
    csv_path: str | Path,
    max_t: float = 6.0,
    gripper_open_rad: float = 0.55,
) -> tuple[np.ndarray, np.ndarray]:
    """trial CSV 에서 닫힘 명령 전 0~max_t 구간의 관절 궤적(정책 좌표)을 추출한다."""
    rows = list(csv.DictReader(Path(csv_path).open(encoding="utf-8")))
    if not rows:
        raise ValueError(f"Trajectory CSV is empty: {csv_path}")

    ts_list: list[float] = []
    qs_list: list[list[float]] = []
    for r in rows:
        t = float(r["t"])
        if t > float(max_t):
            break
        if "a_grip" in r and r["a_grip"] != "" and float(r["a_grip"]) > 0.0:
            break
        if "tgt_gripper" in r and r["tgt_gripper"] != "" and float(r["tgt_gripper"]) < 0.3:
            break
        q = [float(r[f"q_{n}"]) for n in JOINT_NAMES]
        q[GRIPPER_INDEX] = float(gripper_open_rad)
        ts_list.append(t)
        qs_list.append(q)

    if len(ts_list) < 2:
        raise ValueError(f"Not enough pre-close samples (<= {max_t}s) in {csv_path}")
    return np.asarray(ts_list, dtype=float), np.asarray(qs_list, dtype=float)


def resample_trajectory(
    ts: np.ndarray,
    qs: np.ndarray,
    rate_hz: float = 20.0,
    speed: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """관절 궤적을 rate_hz 주기와 speed 배속으로 선형 리샘플링한다."""
    if rate_hz <= 0.0:
        raise ValueError("rate_hz must be positive")
    if speed <= 0.0:
        raise ValueError("speed must be positive")
    ts = np.asarray(ts, dtype=float)
    qs = np.asarray(qs, dtype=float)
    if len(ts) < 2:
        raise ValueError("Need at least 2 samples to resample")

    ts_rel = ts - ts[0]
    dur_src = float(ts_rel[-1])
    dt = 1.0 / float(rate_hz)
    dur_out = dur_src / float(speed)
    t_out = np.arange(0.0, dur_out + 1e-9, dt, dtype=float)
    t_query = np.clip(t_out * float(speed), 0.0, dur_src)

    qs_out = np.empty((len(t_out), qs.shape[1]), dtype=float)
    for j in range(qs.shape[1]):
        qs_out[:, j] = np.interp(t_query, ts_rel, qs[:, j])
    return t_out, qs_out


def truncate_trajectory_by_min_z(
    qs: np.ndarray,
    kin: ArmKinematics,
    min_z: float = 0.03,
) -> tuple[np.ndarray, int | None]:
    """grasp_point z < min_z 인 첫 웨이포인트 직전에서 궤적을 절단한다."""
    qs = np.asarray(qs, dtype=float)
    cut_idx: int | None = None
    for i in range(len(qs)):
        gp = kin.fk(qs[i])["grasp_point"]
        if float(gp[2]) < float(min_z):
            cut_idx = i
            break
    if cut_idx is not None:
        return qs[:cut_idx].copy(), cut_idx
    return qs.copy(), None


def build_occlusion_row(
    t: float,
    q_meas_pol: Sequence[float],
    visible: bool,
    cxy: Sequence[float] | None,
    kin: ArmKinematics,
    ref_xy: Sequence[float],
) -> list:
    """가림 지도 CSV 한 행을 생성한다."""
    q = np.asarray(q_meas_pol, dtype=float)
    gp = kin.fk(q)["grasp_point"]
    d_h = float(math.hypot(float(gp[0]) - float(ref_xy[0]), float(gp[1]) - float(ref_xy[1])))
    cx = round(float(cxy[0]), 5) if (visible and cxy is not None) else ""
    cy = round(float(cxy[1]), 5) if (visible and cxy is not None) else ""
    return [
        round(float(t), 3),
        *[round(float(v), 5) for v in q],
        int(bool(visible)),
        cx,
        cy,
        round(float(gp[0]), 5),
        round(float(gp[1]), 5),
        round(float(gp[2]), 5),
        round(d_h, 5),
    ]


def analyze_occlusion_csv(
    csv_path: str | Path,
    ref_xy: Sequence[float] | None = None,
    bias_thresh_m: float = 0.003,
) -> dict:
    """기록된 가림 지도 CSV 를 분석해 편향 시작 거리, 최대 편향, 소실 거리를 추정한다."""
    rows = list(csv.DictReader(Path(csv_path).open(encoding="utf-8")))
    if not rows:
        raise ValueError(f"Occlusion CSV is empty: {csv_path}")

    vis = np.array([int(r["cube_visible"]) for r in rows], dtype=int)
    d_h = np.array([float(r["d_horizontal"]) for r in rows], dtype=float)
    gp_z = np.array([float(r["grasp_point_z"]) for r in rows], dtype=float)
    cxy = np.full((len(rows), 2), np.nan, dtype=float)
    for i, r in enumerate(rows):
        if vis[i] == 1 and r["cube_x"] != "" and r["cube_y"] != "":
            cxy[i, 0] = float(r["cube_x"])
            cxy[i, 1] = float(r["cube_y"])

    if ref_xy is None:
        far_mask = (vis == 1) & (d_h >= 0.055) & np.isfinite(cxy[:, 0])
        if np.any(far_mask):
            ref = np.median(cxy[far_mask], axis=0)
        else:
            vis_mask = (vis == 1) & np.isfinite(cxy[:, 0])
            ref = cxy[vis_mask][0] if np.any(vis_mask) else np.array([0.303, 0.0])
    else:
        ref = np.asarray(ref_xy, dtype=float)

    vis_valid = (vis == 1) & np.isfinite(cxy[:, 0])
    err_xy = np.full((len(rows), 2), np.nan, dtype=float)
    err_norm = np.full(len(rows), np.nan, dtype=float)
    err_xy[vis_valid] = cxy[vis_valid] - ref
    err_norm[vis_valid] = np.linalg.norm(err_xy[vis_valid], axis=1)

    # 접근 순서상 가장 먼저 bias_thresh_m 이상 편향이 시작된 지점 (d_horizontal)
    bias_idx = np.where(vis_valid & (err_norm >= float(bias_thresh_m)))[0]
    bias_start_m = float(d_h[bias_idx[0]]) if len(bias_idx) > 0 else None

    if np.any(vis_valid):
        max_idx = int(np.nanargmax(err_norm))
        max_bias_m = float(err_norm[max_idx])
        max_bias_dx_m = float(err_xy[max_idx, 0])
        max_bias_dy_m = float(err_xy[max_idx, 1])
    else:
        max_bias_m = 0.0
        max_bias_dx_m = 0.0
        max_bias_dy_m = 0.0

    # 연속 소실 시작 지점: 마지막으로 보인 프레임 직전/직후 거리
    loss_d_m = None
    loss_z_m = None
    invis_idx = np.where(vis == 0)[0]
    if len(invis_idx) > 0:
        # 2틱 이상 연속 소실 시작점 찾기
        for idx in invis_idx:
            if idx + 1 < len(vis) and np.all(vis[idx : min(len(vis), idx + 3)] == 0):
                loss_d_m = float(d_h[idx])
                loss_z_m = float(gp_z[idx])
                break
        if loss_d_m is None:
            loss_d_m = float(d_h[invis_idx[0]])
            loss_z_m = float(gp_z[invis_idx[0]])

    bias_dir = "+x" if abs(max_bias_dx_m) >= abs(max_bias_dy_m) and max_bias_dx_m >= 0 else (
        "-x" if abs(max_bias_dx_m) >= abs(max_bias_dy_m) else ("+y" if max_bias_dy_m >= 0 else "-y")
    )
    bias_start_val = round(bias_start_m, 5) if bias_start_m is not None else None
    loss_d_val = round(loss_d_m, 5) if loss_d_m is not None else None

    return {
        "rows": len(rows),
        "visible_fraction": float(vis.mean()),
        "ref_xy": [round(float(ref[0]), 5), round(float(ref[1]), 5)],
        "min_d_horizontal_m": round(float(d_h.min()), 5),
        "min_gp_z_m": round(float(gp_z.min()), 5),
        "bias_start_m": bias_start_val,
        "loss_dist_m": loss_d_val,
        "bias_max_m": round(max_bias_m, 5),
        "bias_dir": bias_dir,
        "occlusion_bias_start_m": bias_start_val,
        "occlusion_loss_m": loss_d_val,
        "occlusion_loss_gp_z_m": round(loss_z_m, 5) if loss_z_m is not None else None,
        "occlusion_bias_max_m": round(max_bias_m, 5),
        "occlusion_bias_dx_m": round(max_bias_dx_m, 5),
        "occlusion_bias_dy_m": round(max_bias_dy_m, 5),
    }


def confirm_no_concurrent_runner(joint_target_topic: str, auto_yes: bool = False) -> bool:
    """policy_runner.py 와의 /joint_targets 충돌 방지를 위한 경고 및 확인 프롬프트."""
    print("=" * 68)
    print(f"[경고] 이 도구는 '{joint_target_topic}' 토픽에 직접 목표 관절각을 발행합니다.")
    print("       policy_runner.py 가 동시에 실행 중이면 명령 충돌로 위험합니다!")
    print("       반드시 policy_runner.py 를 종료(Ctrl+C)한 뒤 진행하세요.")
    print("       큐브는 작업판 (0.303, 0.000) 위치에 놓고 시작 후 손대지 마세요.")
    print("=" * 68)
    if auto_yes:
        return True
    ans = input("policy_runner.py 종료 및 안전 확인 완료 시 Enter (중단: n): ").strip().lower()
    return ans not in ("n", "no", "q", "quit")


def run_selftest() -> int:
    """ROS 없이 순수 로직과 파일 파싱·리샘플링·안전 절단·분석기를 오프라인 검증한다."""
    rcfg, run_cfg = load_configs(ROOT / "real/config/real.yaml")
    # 20261130_214814_trial1.csv 는 0° 수직 파지(A_sym_v8) 궤적이므로 ready 자세 비교에 해당 run 설정을 사용
    traj_run_cfg = yaml.safe_load((ROOT / "runs/A_sym_v8/run_config.yaml").read_text(encoding="utf-8"))
    kin = build_kinematics(run_cfg)
    q_ready = ready_pose(traj_run_cfg, kin)
    rn = rcfg["runner"]

    # 1) trial1 궤적 로드 및 닫힘 전 절단 확인
    traj_path = ROOT / "logs/real/20261130_214814_trial1.csv"
    ts, qs = load_approach_trajectory(traj_path, max_t=6.0, gripper_open_rad=run_cfg["robot"]["gripper_open_rad"])
    assert len(ts) >= 100 and ts[-1] <= 6.0, f"unexpected length/t: {len(ts)}, {ts[-1]}"
    assert np.allclose(qs[:, GRIPPER_INDEX], run_cfg["robot"]["gripper_open_rad"]), "gripper must remain open"

    # 2) 시작 자세 ready 근처 판별 확인
    near, diff = is_near_ready(qs[0], q_ready, tol_rad=0.08)
    assert near, f"trial1 start should be near ready, got diff={diff:.4f}"
    far, _ = is_near_ready(qs[-1], q_ready, tol_rad=0.08)
    assert not far, "end of approach must not be near ready"

    # 3) 0.5배속 리샘플링 검증
    t_res, q_res = resample_trajectory(ts, qs, rate_hz=rn["rate_hz"], speed=0.5)
    expected_dur = (ts[-1] - ts[0]) / 0.5
    assert abs(t_res[-1] - expected_dur) <= 0.06, f"duration mismatch: {t_res[-1]} vs {expected_dur}"
    assert np.allclose(q_res[:, GRIPPER_INDEX], run_cfg["robot"]["gripper_open_rad"]), "resampled gripper altered"

    # 4) --min-z 0.03 안전 절단 확인
    q_safe, cut_idx = truncate_trajectory_by_min_z(q_res, kin, min_z=0.03)
    assert cut_idx is not None and len(q_safe) > 10, "expected min-z cutoff before end of approach"
    z_vals = [float(kin.fk(q)["grasp_point"][2]) for q in q_safe]
    assert min(z_vals) >= 0.03, f"retained waypoint violated min_z: {min(z_vals)}"
    z_cut = float(kin.fk(q_res[cut_idx])["grasp_point"][2])
    assert z_cut < 0.03, f"cut index z should be < 0.03, got {z_cut}"

    # 5) 스텝 변화 상한 및 gripper offset 변환 검증
    q_far_target = q_ready.copy()
    q_far_target[1] += 1.0  # > max_target_jump_rad (0.35)
    q_raw = policy_to_raw_q(
        q_far_target,
        kin.ranges,
        gripper_offset_rad=rn["gripper_offset_rad"],
        gripper_open_boost_rad=rn["gripper_open_boost_rad"],
        q_meas_pol=q_ready,
        step_limit=rn["max_target_jump_rad"],
    )
    assert abs((q_raw[1] - q_ready[1]) - rn["max_target_jump_rad"]) < 1e-9, "step_limit clip failed"
    q_back = raw_to_policy_q(q_raw, rn["gripper_offset_rad"])
    expected_boost = float(rn["gripper_open_boost_rad"]) if q_ready[GRIPPER_INDEX] > 0.3 else 0.0
    assert abs(q_back[GRIPPER_INDEX] - (q_ready[GRIPPER_INDEX] + expected_boost)) < 1e-9, (
        f"open gripper offset+boost roundtrip failed: got {q_back[GRIPPER_INDEX]}, "
        f"expected {q_ready[GRIPPER_INDEX] + expected_boost}"
    )

    q_closed_target = q_ready.copy()
    q_closed_target[GRIPPER_INDEX] = 0.10
    q_raw_closed = policy_to_raw_q(
        q_closed_target,
        kin.ranges,
        gripper_offset_rad=rn["gripper_offset_rad"],
        gripper_open_boost_rad=rn["gripper_open_boost_rad"],
    )
    q_back_closed = raw_to_policy_q(q_raw_closed, rn["gripper_offset_rad"])
    assert abs(q_back_closed[GRIPPER_INDEX] - 0.10) < 1e-9, (
        f"closed gripper offset roundtrip failed (boost must be 0.0): got {q_back_closed[GRIPPER_INDEX]}"
    )

    # 6) 합성 가림 CSV 기록 및 분석기 검증
    ref_xy = (0.303, 0.0)
    with tempfile.TemporaryDirectory() as td:
        csv_p = Path(td) / "occ_test.csv"
        with csv_p.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(LEGACY_OCCLUSION_CSV_COLUMNS)    # 12/09 이전 형식 호환 시험
            for idx, q in enumerate(q_safe):
                t_val = idx / rn["rate_hz"]
                gp = kin.fk(q)["grasp_point"]
                d_h = math.hypot(gp[0] - ref_xy[0], gp[1] - ref_xy[1])
                if d_h <= 0.022:
                    vis, cxy = False, None
                elif d_h <= 0.034:
                    vis, cxy = True, [ref_xy[0] + 0.008, ref_xy[1]]
                else:
                    vis, cxy = True, [ref_xy[0], ref_xy[1]]
                w.writerow(build_occlusion_row(t_val, q, vis, cxy, kin, ref_xy))
        summary = analyze_occlusion_csv(csv_p, ref_xy=ref_xy, bias_thresh_m=0.003)
        assert summary["occlusion_bias_start_m"] is not None and 0.030 <= summary["occlusion_bias_start_m"] <= 0.036
        assert summary["occlusion_loss_m"] is not None and 0.020 <= summary["occlusion_loss_m"] <= 0.023
        assert abs(summary["occlusion_bias_max_m"] - 0.008) < 1e-4

    print(
        f"SELFTEST PASS lab_occlusion_map: safe_steps={len(q_safe)}/{len(q_res)}, "
        f"cut_z={z_cut:.4f}m, syn_bias_start={summary['occlusion_bias_start_m']:.4f}m, "
        f"syn_loss={summary['occlusion_loss_m']:.4f}m"
    )
    return 0


def main() -> None:
    ap = argparse.ArgumentParser(description="실습실 가림 지도 실측 도구")
    ap.add_argument("--config", default=str(ROOT / "real/config/real.yaml"))
    ap.add_argument("--traj", default=str(ROOT / "logs/real/20261130_214814_trial1.csv"))
    ap.add_argument("--speed", type=float, default=0.5, help="재생 배속 (기본 0.5)")
    ap.add_argument("--max-t", type=float, default=6.0, help="원본 궤적 최대 시간 [s]")
    ap.add_argument("--min-z", type=float, default=0.03, help="이 grasp_point z [m] 미만 구간 직전에 정지")
    ap.add_argument("--cube-xy", type=float, nargs=2, default=(0.303, 0.0), help="고정 큐브 기준 좌표 [m]")
    ap.add_argument("--ready-tol", type=float, default=0.08, help="시작 전 ready 자세 허용 오차 [rad]")
    ap.add_argument("--move-ready", action="store_true", help="시작 전 ready 자세까지 안전 램프로 자동 이동")
    ap.add_argument("--out", default=None, help="출력 CSV 경로 (기본 logs/real/occlusion_map_<ts>.csv)")
    ap.add_argument("--yes", action="store_true", help="확인 프롬프트 자동 승인")
    ap.add_argument("--analyze", default=None, help="기존 가림 지도 CSV 분석만 수행")
    ap.add_argument("--selftest", action="store_true", help="ROS 없이 오프라인 자체 시험 실행")
    args, ros_args = ap.parse_known_args()

    if args.selftest:
        raise SystemExit(run_selftest())

    if args.analyze:
        summary = analyze_occlusion_csv(args.analyze, ref_xy=args.cube_xy)
        print(yaml.safe_dump(summary, sort_keys=False, allow_unicode=True))
        return

    rcfg, run_cfg = load_configs(args.config)
    rn = rcfg["runner"]
    ros = rcfg["ros"]
    kin = build_kinematics(run_cfg)
    q_ready = ready_pose(run_cfg, kin)
    grip_open = float(run_cfg["robot"]["gripper_open_rad"])

    ts_src, qs_src = load_approach_trajectory(args.traj, max_t=args.max_t, gripper_open_rad=grip_open)
    t_res, q_res = resample_trajectory(ts_src, qs_src, rate_hz=float(rn["rate_hz"]), speed=float(args.speed))
    q_traj, cut_idx = truncate_trajectory_by_min_z(q_res, kin, min_z=float(args.min_z))
    if len(q_traj) < 2:
        raise SystemExit(f"--min-z={args.min_z} 조건에서 실행 가능한 웨이포인트가 부족합니다 ({len(q_traj)}).")

    if not confirm_no_concurrent_runner(ros["joint_target_topic"], auto_yes=args.yes):
        print("사용자 요청으로 중단했습니다.")
        return

    log_dir = ROOT / rn["log_dir"]
    log_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_csv = Path(args.out) if args.out else log_dir / f"occlusion_map_{stamp}.csv"
    out_yaml = out_csv.with_suffix(".yaml")

    import rclpy
    from rclpy.node import Node
    from sensor_msgs.msg import JointState
    from std_msgs.msg import Float64MultiArray

    class OcclusionMapNode(Node):
        def __init__(self) -> None:
            super().__init__("lab_occlusion_map")
            self.pub = self.create_publisher(JointState, ros["joint_target_topic"], 10)
            self.create_subscription(JointState, ros["joint_state_topic"], self.on_joint, 10)
            self.create_subscription(Float64MultiArray, ros["cube_topic"], self.on_cube, 10)
            self.q_pol: np.ndarray | None = None
            self.q_time = 0.0
            self.q_stamp = float("nan")
            self.cube_xy: np.ndarray | None = None
            self.cube_time = 0.0
            self.grip_off = float(rn.get("gripper_offset_rad", 0.0))
            self.grip_boost = float(rn.get("gripper_open_boost_rad", 0.0))
            self.max_jump = float(rn["max_target_jump_rad"])
            self.ready_step = float(rn.get("ready_step_rad", 0.15))

        def on_joint(self, msg: JointState) -> None:
            pos = dict(zip(msg.name, msg.position))
            if all(n in pos for n in JOINT_NAMES):
                self.q_pol = raw_to_policy_q([pos[n] for n in JOINT_NAMES], self.grip_off)
                self.q_time = time.monotonic()
                self.q_stamp = header_stamp(msg)

        def on_cube(self, msg: Float64MultiArray) -> None:
            x, y, _yaw, valid = msg.data[:4]
            if valid > 0.5:
                self.cube_xy = np.array([float(x), float(y)], dtype=float)
                self.cube_time = time.monotonic()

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
    node = OcclusionMapNode()
    dt = 1.0 / float(rn["rate_hz"])
    recorded_rows: list[list] = []

    try:
        # 1) 초기 joint_states 수신 대기 및 다른 publisher 충돌 확인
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

        # 2) 시작 전 ready 자세 확인 (필요 시 --move-ready 로 안전 램프)
        ok_ready, diff_ready = is_near_ready(node.q_pol, q_ready, tol_rad=float(args.ready_tol))
        if not ok_ready:
            if not args.move_ready:
                raise RuntimeError(
                    f"현재 자세가 ready 와 {diff_ready:.3f} rad 차이납니다 (> {args.ready_tol}). "
                    "ready 로 이동하거나 --move-ready 옵션을 사용하세요."
                )
            node.get_logger().info(f"ready 자세로 안전 이동 중 (오차 {diff_ready:.3f} rad)...")
            ramp_t0 = time.monotonic()
            # 접힌 휴지 자세(오차 ~1.75 rad)에서는 실효 ~0.19 rad/s 라 고정 8 s 로는 부족했다 (12/07 실측).
            ramp_timeout = max(8.0, diff_ready / 0.15 + 3.0)
            while rclpy.ok() and time.monotonic() - ramp_t0 < ramp_timeout:
                spin_drain(node, timeout_sec=0.02)
                if time.monotonic() - node.q_time > float(rn["joint_timeout_s"]):
                    raise RuntimeError("ready 이동 중 joint_states 타임아웃")
                node.send_pol(q_ready, step_limit=node.ready_step)
                ok_r, _ = is_near_ready(node.q_pol, q_ready, tol_rad=0.05)
                if ok_r and abs(float(node.q_pol[GRIPPER_INDEX]) - grip_open) <= 0.12:
                    break
                time.sleep(dt)
            ok_ready, diff_ready = is_near_ready(node.q_pol, q_ready, tol_rad=float(args.ready_tol))
            if not ok_ready:
                raise RuntimeError(f"ready 도달 실패 (남은 오차 {diff_ready:.3f} rad)")

        node.get_logger().info(
            f"가림 지도 시작: {len(q_traj)} ticks ({len(q_traj) * dt:.1f}s), speed={args.speed}x, "
            f"min_z={args.min_z}m (cut_idx={cut_idx}), ref_xy={args.cube_xy}"
        )

        # 3) 궤적 재생 + 기록
        t_start = time.monotonic()
        for step_idx, q_wp in enumerate(q_traj):
            target_t = t_start + step_idx * dt
            while rclpy.ok():
                spin_drain(node, timeout_sec=0.005)
                if time.monotonic() >= target_t:
                    break
            now = time.monotonic()
            if now - node.q_time > float(rn["joint_timeout_s"]):
                raise RuntimeError("재생 중 joint_states 타임아웃(안전 정지)")
            q_cmd = q_wp.copy()
            q_cmd[GRIPPER_INDEX] = grip_open  # 그리퍼 열림 강제 유지
            node.send_pol(q_cmd, step_limit=node.max_jump)

            fresh_cube = node.cube_xy is not None and (now - node.cube_time) <= float(rn["cube_timeout_s"])
            recorded_rows.append(
                [*build_occlusion_row(
                    t=now - t_start,
                    q_meas_pol=node.q_pol,
                    visible=fresh_cube,
                    cxy=node.cube_xy if fresh_cube else None,
                    kin=kin,
                    ref_xy=args.cube_xy,
                ), f"{node.q_stamp:.6f}"]
            )
    except KeyboardInterrupt:
        node.get_logger().warn("Ctrl+C 감지: 현재 자세를 유지하고 종료합니다.")
    finally:
        node.hold_current()
        if recorded_rows:
            with out_csv.open("w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(OCCLUSION_CSV_COLUMNS)
                w.writerows(recorded_rows)
            summary = analyze_occlusion_csv(out_csv, ref_xy=args.cube_xy)
            out_yaml.write_text(yaml.safe_dump(summary, sort_keys=False, allow_unicode=True), encoding="utf-8")
            print(f"\n저장 완료: {out_csv} ({len(recorded_rows)} rows)")
            print(f"요약 YAML: {out_yaml}")
            print(yaml.safe_dump(summary, sort_keys=False, allow_unicode=True))
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
