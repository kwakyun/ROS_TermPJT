"""[R0-2] 서보 계단 응답(불감대·정상상태 오차·상승시간·지연) 실측 도구 (PC, ROS 2).

기본 시험 자세(1일차 정지 자세 근처 공중 grasp_point ≈ (0.320, 0.000, 0.050))에서
지정 관절(기본 elbow_flex, shoulder_lift)에 ±0.005, 0.01, 0.02, 0.03, 0.04, 0.06 rad
계단 명령을 1.5 s 간격으로 인가하고 /real/joint_states 응답을 CSV + 요약 YAML 로 저장한다.

실행:
  python3 -m tools.servo_step_test --config real/config/real.yaml
  python3 -m tools.servo_step_test --analyze logs/real/servo_step_YYYYmmdd_HHMMSS.csv
  python3 -m tools.servo_step_test --selftest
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

DEFAULT_TEST_JOINTS = ("elbow_flex", "shoulder_lift")
DEFAULT_AMPLITUDES = (0.005, 0.01, 0.02, 0.03, 0.04, 0.06)
DEFAULT_TEST_XYZ = (0.320, 0.000, 0.050)

LEGACY_STEP_CSV_COLUMNS = [
    "t",
    "phase",
    "step_id",
    "joint",
    "delta_rad",
    "q_before_rad",
    "cmd_rad",
    "meas_rad",
    *[f"q_{n}" for n in JOINT_NAMES],
]
# 12/09 부터 끝에 두 열 추가 (기존 열 순서·이름 불변 → servo_identify·d5_analyze 는 이름으로 읽어 그대로 호환).
#   meas_stamp: 그 행에 쓴 측정의 /real/joint_states header.stamp [s] (Jetson 벽시계)
#   cmd_stamp : 그 행에서 발행한 /joint_targets header.stamp [s] (PC 벽시계)
# 12/09 이전 CSV(두 열 없음)는 측정이 spin_once 큐 적체로 최대 ~0.5 s 늦게 기록됐을 수 있다 (real/lab/README D6).
STEP_CSV_COLUMNS = [*LEGACY_STEP_CSV_COLUMNS, "meas_stamp", "cmd_stamp"]


def header_stamp(msg) -> float:
    """ROS 메시지 header.stamp → 초."""
    return float(msg.header.stamp.sec) + 1e-9 * float(msg.header.stamp.nanosec)


def spin_drain(node, timeout_sec: float = 0.0, max_callbacks: int = 1000) -> int:
    """대기 중인 콜백을 모두 처리한다. 첫 콜백만 timeout_sec 까지 기다리고 이후는 기다리지 않는다. 반환: 처리 수.

    rclpy.spin_once 는 호출당 콜백 1개만 처리한다. 루프 주기 ≥ 측정 발행 주기(20 Hz)이면 구독 큐(KEEP_LAST 10)에
    측정이 쌓여 최대 ~0.5 s 묵은 값을 쓰게 된다 (12/09 real/lab D6 시연: 대기 중앙값 0.18 s).
    gripper_timing·lab_occlusion_map 도 이 함수를 쓴다 (단일 구현)."""
    from rclpy.executors import ShutdownException, SingleThreadedExecutor, TimeoutException

    ex = getattr(node, "_drain_executor", None)
    if ex is None:
        ex = SingleThreadedExecutor(context=node.context)
        ex.add_node(node)
        node._drain_executor = ex
    n = 0
    wait = float(timeout_sec)
    while n < max_callbacks:
        try:
            handler, _entity, _node = ex.wait_for_ready_callbacks(timeout_sec=wait)
        except (TimeoutException, ShutdownException):
            break
        handler()
        exc = handler.exception()
        if exc is not None:
            raise exc
        n += 1
        wait = 0.0
    return n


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


def compute_test_pose(
    kin: ArmKinematics,
    target_xyz: Sequence[float] = DEFAULT_TEST_XYZ,
    gripper_open_rad: float = 0.55,
) -> tuple[np.ndarray, float]:
    """1일차 정지 자세 근처 공중(기본 z=0.05 m)의 시험 기준 자세를 IK 로 산출한다."""
    q_seed = np.array([0.0, 0.7, -0.7, 1.5, 0.0, float(gripper_open_rad)], dtype=float)
    q_base, err_m = kin.solve(q_seed, np.asarray(target_xyz, dtype=float))
    if err_m > 0.005:
        raise RuntimeError(f"Test pose IK error too large: {err_m * 1000:.2f} mm")
    return q_base, float(err_m)


def build_step_schedule(
    joints: Sequence[str] = DEFAULT_TEST_JOINTS,
    amplitudes: Sequence[float] = DEFAULT_AMPLITUDES,
) -> list[tuple[str, int, float]]:
    """관절별 (+amp, -amp) 계단 시험 스케줄 목록을 생성한다."""
    schedule: list[tuple[str, int, float]] = []
    for jname in joints:
        if jname not in JOINT_NAMES:
            raise ValueError(f"Unknown joint '{jname}'; valid={JOINT_NAMES}")
        jidx = JOINT_NAMES.index(jname)
        for amp in amplitudes:
            a = abs(float(amp))
            schedule.append((jname, jidx, +a))
            schedule.append((jname, jidx, -a))
    return schedule


def analyze_single_step(
    t_rel: Sequence[float],
    q_meas: Sequence[float],
    q_before: float,
    delta: float,
    cmd_rad: float,
    move_thresh_rad: float = 0.0025,
) -> dict:
    """단일 계단 응답 시계열에서 이동 여부, 정상상태 오차, 10~90% 상승시간, 지연을 계산한다."""
    t_arr = np.asarray(t_rel, dtype=float)
    q_arr = np.asarray(q_meas, dtype=float)
    if len(t_arr) < 3:
        raise ValueError("Need at least 3 samples in a step window")

    tail_n = max(1, min(5, len(q_arr) // 5))
    q_final = float(np.median(q_arr[-tail_n:]))
    actual_delta = q_final - float(q_before)
    ss_error = float(cmd_rad) - q_final

    # 명령 방향으로 move_thresh_rad 이상 실제 변위가 생겼는지 판정
    moved = (abs(actual_delta) >= float(move_thresh_rad)) and (actual_delta * float(delta) > 0.0)

    rise_time_s = None
    t90_from_cmd_s = None
    lag_steps = None

    if moved:
        progress = (q_arr - float(q_before)) / actual_delta
        t10 = _first_crossing_time(t_arr, progress, 0.10)
        t90 = _first_crossing_time(t_arr, progress, 0.90)
        if t10 is not None and t90 is not None and t90 >= t10:
            rise_time_s = round(float(t90 - t10), 4)
        if t90 is not None:
            t90_from_cmd_s = round(float(t90), 4)

        # 명령 직후 k=1 부터 첫 move_thresh_rad 초과 시점으로 지연 스텝 추정
        # 0-lag 서보는 k=1 에서 움직이기 시작하므로 onset_idx - 1 이 lag_steps 가 된다.
        disp = np.abs(q_arr - float(q_before))
        onset = np.where(disp[1:] >= float(move_thresh_rad))[0]
        if len(onset) > 0:
            onset_k = int(onset[0]) + 1
            lag_steps = max(0, onset_k - 1)

    return {
        "delta_rad": round(float(delta), 5),
        "q_before_rad": round(float(q_before), 5),
        "cmd_rad": round(float(cmd_rad), 5),
        "q_final_rad": round(q_final, 5),
        "actual_delta_rad": round(actual_delta, 5),
        "ss_error_rad": round(ss_error, 5),
        "abs_ss_error_rad": round(abs(ss_error), 5),
        "moved": bool(moved),
        "rise_time_s": rise_time_s,
        "t90_from_cmd_s": t90_from_cmd_s,
        "lag_steps": lag_steps,
    }


def _first_crossing_time(t_arr: np.ndarray, values: np.ndarray, thresh: float) -> float | None:
    """단조/준단조 진행률 배열에서 thresh 를 처음 넘은 시각을 선형 보간해 반환한다."""
    hits = np.where(values >= thresh)[0]
    if len(hits) == 0:
        return None
    idx = int(hits[0])
    if idx == 0:
        return float(t_arr[0])
    v0, v1 = float(values[idx - 1]), float(values[idx])
    t0, t1 = float(t_arr[idx - 1]), float(t_arr[idx])
    if abs(v1 - v0) < 1e-12:
        return t1
    frac = float(np.clip((thresh - v0) / (v1 - v0), 0.0, 1.0))
    return t0 + frac * (t1 - t0)


def analyze_step_csv(csv_path: str | Path, move_thresh_rad: float = 0.0025) -> dict:
    """저장된 계단 응답 CSV 를 분석해 A5 ServoModel 호환 요약 딕셔너리를 반환한다."""
    rows = list(csv.DictReader(Path(csv_path).open(encoding="utf-8")))
    if not rows:
        raise ValueError(f"Step test CSV is empty: {csv_path}")

    by_step: dict[int, list[dict]] = {}
    for r in rows:
        if r["phase"] != "step":
            continue
        sid = int(r["step_id"])
        by_step.setdefault(sid, []).append(r)

    per_joint_steps: dict[str, list[dict]] = {}
    for sid in sorted(by_step):
        seg = by_step[sid]
        jname = seg[0]["joint"]
        t0 = float(seg[0]["t"])
        t_rel = [float(r["t"]) - t0 for r in seg]
        q_meas = [float(r["meas_rad"]) for r in seg]
        q_before = float(seg[0]["q_before_rad"])
        delta = float(seg[0]["delta_rad"])
        cmd_rad = float(seg[0]["cmd_rad"])
        res = analyze_single_step(
            t_rel=t_rel,
            q_meas=q_meas,
            q_before=q_before,
            delta=delta,
            cmd_rad=cmd_rad,
            move_thresh_rad=move_thresh_rad,
        )
        res["step_id"] = sid
        per_joint_steps.setdefault(jname, []).append(res)

    deadband_by_joint: dict[str, float] = {}
    deadband_dir_by_joint: dict[str, float] = {}
    lag_by_joint: dict[str, int] = {}
    joints_summary: dict[str, dict] = {}

    for jname, step_list in per_joint_steps.items():
        by_amp: dict[float, list[dict]] = {}
        for s in step_list:
            by_amp.setdefault(abs(s["delta_rad"]), []).append(s)

        amps_sorted = sorted(by_amp)
        amp_moved = {a: any(item["moved"] for item in by_amp[a]) for a in amps_sorted}
        moving_amps = [a for a in amps_sorted if amp_moved[a]]
        min_moving = min(moving_amps) if moving_amps else None
        stalled_below = [a for a in amps_sorted if not amp_moved[a] and (min_moving is None or a < min_moving)]
        max_stalled = max(stalled_below) if stalled_below else 0.0

        if min_moving is None:
            est_deadband = max_stalled
        elif max_stalled > 0.0:
            est_deadband = 0.5 * (max_stalled + min_moving)
        else:
            est_deadband = 0.0

        moved_steps = [s for s in step_list if s["moved"]]
        ss_errs = [s["abs_ss_error_rad"] for s in moved_steps]
        rises = [s["rise_time_s"] for s in moved_steps if s["rise_time_s"] is not None]
        lags = [s["lag_steps"] for s in moved_steps if s["lag_steps"] is not None and abs(s["delta_rad"]) >= 0.02]
        if not lags:
            lags = [s["lag_steps"] for s in moved_steps if s["lag_steps"] is not None]

        est_lag = int(round(float(np.median(lags)))) if lags else 0
        deadband_by_joint[jname] = round(float(est_deadband), 5)
        lag_by_joint[jname] = est_lag

        # 방향별 불감대: 해당 방향에서 움직이지 않은 최대 지령 |delta| (모두 움직였으면 0.0)
        db_pos = max((abs(s["delta_rad"]) for s in step_list if s["delta_rad"] > 0 and not s["moved"]), default=0.0)
        db_neg = max((abs(s["delta_rad"]) for s in step_list if s["delta_rad"] < 0 and not s["moved"]), default=0.0)
        db_dir = max(db_pos, db_neg)
        deadband_dir_by_joint[jname] = round(float(db_dir), 5)

        joints_summary[jname] = {
            "deadband_rad": round(float(est_deadband), 5),
            "deadband_pos_rad": round(float(db_pos), 5),
            "deadband_neg_rad": round(float(db_neg), 5),
            "deadband_dir_rad": round(float(db_dir), 5),
            "min_moving_step_rad": min_moving,
            "max_stalled_step_rad": round(float(max_stalled), 5),
            "lag_steps": est_lag,
            "ss_error_mean_rad": round(float(np.mean(ss_errs)), 5) if ss_errs else None,
            "ss_error_max_rad": round(float(np.max(ss_errs)), 5) if ss_errs else None,
            "rise_time_mean_s": round(float(np.mean(rises)), 4) if rises else None,
            "n_steps": len(step_list),
            "n_moved": len(moved_steps),
            "steps": step_list,
        }

    overall_deadband = max(deadband_by_joint.values()) if deadband_by_joint else 0.0
    overall_lag = int(round(float(np.median(list(lag_by_joint.values()))))) if lag_by_joint else 0

    return {
        "deadband_rad": round(float(overall_deadband), 5),
        "lag_steps": overall_lag,
        "deadband_rad_by_joint": deadband_by_joint,
        "lag_steps_by_joint": lag_by_joint,
        "deadband_dir_rad": round(float(max(deadband_dir_by_joint.values())), 5) if deadband_dir_by_joint else 0.0,
        "deadband_dir_rad_by_joint": deadband_dir_by_joint,
        "joints": joints_summary,
    }


DIR_DEADBAND_WARN_RAD = 0.03


def directional_deadband_warnings(summary: dict, thresh: float = DIR_DEADBAND_WARN_RAD) -> list[str]:
    """방향별 불감대가 thresh 이상인 관절/방향에 대한 한 줄 경고 목록."""
    msgs: list[str] = []
    for jname, js in summary.get("joints", {}).items():
        for key, label in (("deadband_pos_rad", "양방향"), ("deadband_neg_rad", "음방향")):
            v = float(js.get(key, 0.0))
            if v >= thresh - 1e-9:
                msgs.append(f"[주의] {jname} {label} 불감대 {v:.3f} rad — docs/25 §7 측정·재피팅 진행")
    return msgs


def confirm_no_concurrent_runner(joint_target_topic: str, auto_yes: bool = False) -> bool:
    """policy_runner.py 와의 /joint_targets 충돌 방지를 위한 경고 및 확인 프롬프트."""
    print("=" * 68)
    print(f"[경고] 이 도구는 '{joint_target_topic}' 토픽에 직접 관절 계단 명령을 발행합니다.")
    print("       policy_runner.py 가 동시에 실행 중이면 명령 충돌로 위험합니다!")
    print("       반드시 policy_runner.py 를 종료(Ctrl+C)한 뒤 진행하세요.")
    print("       작업판 위 큐브는 치우고, 팔 주변 장애물이 없는지 확인하세요.")
    print("=" * 68)
    if auto_yes:
        return True
    ans = input("policy_runner.py 종료 및 작업판 비움 확인 완료 시 Enter (중단: n): ").strip().lower()
    return ans not in ("n", "no", "q", "quit")


def _simulate_servo_step(
    q_before: float,
    delta: float,
    dt: float,
    duration_s: float,
    deadband_rad: float,
    lag_steps: int,
    tau_s: float = 0.12,
) -> tuple[np.ndarray, np.ndarray, float]:
    """--selftest 용 1차 지연 + 불감대 + 전송 지연 서보 시뮬레이터."""
    n = int(round(duration_s / dt))
    t_rel = np.arange(n, dtype=float) * dt
    q_meas = np.empty(n, dtype=float)
    q_cur = float(q_before)
    q_cmd = float(q_before) + float(delta)
    cmd_buf = [float(q_before)] * max(0, lag_steps)
    q_act_target = float(q_before)
    alpha = dt / (tau_s + dt)

    for k in range(n):
        q_meas[k] = q_cur
        cmd_buf.append(q_cmd)
        delayed_cmd = cmd_buf.pop(0)
        if abs(delayed_cmd - q_cur) >= deadband_rad:
            q_act_target = delayed_cmd
        q_cur = q_cur + alpha * (q_act_target - q_cur)
    return t_rel, q_meas, q_cmd


def run_selftest() -> int:
    """ROS 없이 IK 시험 자세, 스케줄, 합성 서보 불감대/지연/상승시간 추정을 검증한다."""
    rcfg, run_cfg = load_configs(ROOT / "real/config/real.yaml")
    kin = build_kinematics(run_cfg)
    rn = rcfg["runner"]

    # 1) 기본 시험 자세 IK 검증 (z ≈ 0.05 m)
    q_base, err_m = compute_test_pose(
        kin, target_xyz=DEFAULT_TEST_XYZ, gripper_open_rad=run_cfg["robot"]["gripper_open_rad"]
    )
    gp = kin.fk(q_base)["grasp_point"]
    assert abs(float(gp[2]) - 0.050) < 0.003, f"expected z~0.05, got {gp[2]}"
    assert err_m < 0.002, f"IK err too high: {err_m}"

    # 2) 스케줄 검증 (2 joints x 6 amps x 2 signs = 24 steps)
    schedule = build_step_schedule(DEFAULT_TEST_JOINTS, DEFAULT_AMPLITUDES)
    assert len(schedule) == 24, f"expected 24 steps, got {len(schedule)}"

    # 3) 합성 서보 응답 생성(elbow deadband=0.035 lag=2, lift deadband=0.015 lag=1) 후 CSV 분석 검증
    dt = 1.0 / float(rn["rate_hz"])
    planted = {
        "elbow_flex": {"deadband": 0.035, "lag": 2},
        "shoulder_lift": {"deadband": 0.015, "lag": 1},
    }
    with tempfile.TemporaryDirectory() as td:
        csv_p = Path(td) / "servo_step_test.csv"
        t_acc = 0.0
        with csv_p.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(LEGACY_STEP_CSV_COLUMNS)          # 12/09 이전 형식 (stamp 열 없음) 호환 시험
            for sid, (jname, jidx, delta) in enumerate(schedule):
                p = planted[jname]
                qb = float(q_base[jidx])
                t_rel, q_seq, cmd_val = _simulate_servo_step(
                    qb, delta, dt=dt, duration_s=1.5, deadband_rad=p["deadband"], lag_steps=p["lag"]
                )
                for k in range(len(t_rel)):
                    q_row = q_base.copy()
                    q_row[jidx] = float(q_seq[k])
                    w.writerow([
                        round(t_acc + float(t_rel[k]), 4),
                        "step",
                        sid,
                        jname,
                        round(delta, 5),
                        round(qb, 5),
                        round(cmd_val, 5),
                        round(float(q_seq[k]), 5),
                        *[round(float(v), 5) for v in q_row],
                    ])
                t_acc += 1.5

        summary = analyze_step_csv(csv_p)
        # 새 형식(끝에 meas_stamp·cmd_stamp)도 같은 요약
        new_p = Path(td) / "servo_step_test_new.csv"
        with csv_p.open(encoding="utf-8") as fi, new_p.open("w", newline="", encoding="utf-8") as fo:
            rd, wr = csv.reader(fi), csv.writer(fo)
            assert next(rd) == LEGACY_STEP_CSV_COLUMNS
            wr.writerow(STEP_CSV_COLUMNS)
            for i, row in enumerate(rd):
                wr.writerow([*row, f"{1000.0 + 0.05 * i:.6f}", f"{999.0 + 0.05 * i:.6f}"])
        assert analyze_step_csv(new_p) == summary, "stamp 열 추가 후 요약이 달라짐"
        # elbow: 0.03 stalled, 0.04 moved -> 0.035
        eb = summary["joints"]["elbow_flex"]
        sl = summary["joints"]["shoulder_lift"]
        assert abs(eb["deadband_rad"] - 0.035) < 1e-6, f"elbow deadband mismatch: {eb}"
        assert eb["lag_steps"] == 2, f"elbow lag mismatch: {eb}"
        assert abs(sl["deadband_rad"] - 0.015) < 1e-6, f"lift deadband mismatch: {sl}"
        assert sl["lag_steps"] == 1, f"lift lag mismatch: {sl}"
        assert eb["rise_time_mean_s"] is not None and 0.1 < eb["rise_time_mean_s"] < 0.8
        assert "deadband_rad" in summary and "lag_steps" in summary
        # 대칭 불감대 합성 데이터: 방향별 지표도 0.03(elbow)/0.01(lift 최대 정지 지령) 수준이어야 한다
        assert abs(eb["deadband_pos_rad"] - 0.03) < 1e-6 and abs(eb["deadband_neg_rad"] - 0.03) < 1e-6, eb
        assert abs(summary["deadband_dir_rad"] - 0.03) < 1e-6, summary["deadband_dir_rad"]
        assert "deadband_dir_rad_by_joint" in summary
        assert any("elbow_flex" in m for m in directional_deadband_warnings(summary))

    print(
        f"SELFTEST PASS servo_step_test: pose_err={err_m*1000:.2f}mm, "
        f"elbow_db={eb['deadband_rad']} (lag={eb['lag_steps']}), "
        f"lift_db={sl['deadband_rad']} (lag={sl['lag_steps']}), "
        f"rise={eb['rise_time_mean_s']}s"
    )
    return 0


def main() -> None:
    ap = argparse.ArgumentParser(description="서보 계단 응답(불감대·오차·상승시간·지연) 측정 도구")
    ap.add_argument("--config", default=str(ROOT / "real/config/real.yaml"))
    ap.add_argument("--joints", nargs="+", default=list(DEFAULT_TEST_JOINTS), help="시험할 관절 이름 목록")
    ap.add_argument("--amplitudes", type=float, nargs="+", default=list(DEFAULT_AMPLITUDES), help="계단 크기 [rad]")
    ap.add_argument("--hold-s", type=float, default=1.5, help="계단당 기록 시간 [s] (기본 1.5)")
    ap.add_argument("--settle-s", type=float, default=0.8, help="계단 전 기준 자세 복귀 대기 [s]")
    ap.add_argument("--base-xyz", type=float, nargs=3, default=list(DEFAULT_TEST_XYZ), help="IK 시험 자세 grasp_point [m]")
    ap.add_argument("--move-thresh", type=float, default=0.0025, help="움직임 판정 최소 변위 [rad]")
    ap.add_argument("--out", default=None, help="출력 CSV 경로 (기본 logs/real/servo_step_<ts>.csv)")
    ap.add_argument("--yes", action="store_true", help="확인 프롬프트 자동 승인")
    ap.add_argument("--analyze", default=None, help="기존 CSV 분석만 수행")
    ap.add_argument("--selftest", action="store_true", help="ROS 없이 오프라인 자체 시험 실행")
    args, ros_args = ap.parse_known_args()

    if args.selftest:
        raise SystemExit(run_selftest())

    if args.analyze:
        summary = analyze_step_csv(args.analyze, move_thresh_rad=float(args.move_thresh))
        print(yaml.safe_dump(summary, sort_keys=False, allow_unicode=True))
        for msg in directional_deadband_warnings(summary):
            print(msg)
        return

    rcfg, run_cfg = load_configs(args.config)
    rn = rcfg["runner"]
    ros = rcfg["ros"]
    kin = build_kinematics(run_cfg)
    grip_open = float(run_cfg["robot"]["gripper_open_rad"])
    q_base, ik_err = compute_test_pose(kin, target_xyz=args.base_xyz, gripper_open_rad=grip_open)
    schedule = build_step_schedule(args.joints, args.amplitudes)

    if not confirm_no_concurrent_runner(ros["joint_target_topic"], auto_yes=args.yes):
        print("사용자 요청으로 중단했습니다.")
        return

    log_dir = ROOT / rn["log_dir"]
    log_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_csv = Path(args.out) if args.out else log_dir / f"servo_step_{stamp}.csv"
    out_yaml = out_csv.with_suffix(".yaml")

    import rclpy
    from rclpy.node import Node
    from sensor_msgs.msg import JointState

    class ServoStepNode(Node):
        def __init__(self) -> None:
            super().__init__("servo_step_test")
            self.pub = self.create_publisher(JointState, ros["joint_target_topic"], 10)
            self.create_subscription(JointState, ros["joint_state_topic"], self.on_joint, 10)
            self.q_pol: np.ndarray | None = None
            self.q_time = 0.0
            self.q_stamp = float("nan")      # 마지막 측정 header.stamp (Jetson 시계)
            self.cmd_stamp = float("nan")    # 마지막 발행 header.stamp (PC 시계)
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
            self.cmd_stamp = header_stamp(m)

        def hold_current(self) -> None:
            if self.q_pol is not None:
                self.send_pol(self.q_pol, step_limit=self.max_jump)

    rclpy.init(args=ros_args)
    node = ServoStepNode()
    dt = 1.0 / float(rn["rate_hz"])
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

        # 1) 안전 램프로 시험 자세 q_base 이동
        node.get_logger().info(f"시험 자세(z={args.base_xyz[2]:.3f}m, IK err={ik_err*1000:.2f}mm)로 이동 중...")
        ramp_t0 = time.monotonic()
        # 휴지 자세에서 출발하면 실효 ~0.19 rad/s → 거리 비례 시간 (12/07: 고정 8 s 로는 도달 전에 시험이 시작될 수 있었음)
        ramp_timeout = max(8.0, float(np.max(np.abs(node.q_pol[:5] - q_base[:5]))) / 0.15 + 3.0)
        while rclpy.ok() and time.monotonic() - ramp_t0 < ramp_timeout:
            spin_drain(node, timeout_sec=0.02)
            if time.monotonic() - node.q_time > float(rn["joint_timeout_s"]):
                raise RuntimeError("시험 자세 이동 중 joint_states 타임아웃")
            node.send_pol(q_base, step_limit=node.ready_step)
            if np.max(np.abs(node.q_pol[:5] - q_base[:5])) <= 0.05:
                break
            time.sleep(dt)
        base_err = float(np.max(np.abs(node.q_pol[:5] - q_base[:5])))
        if base_err > 0.08:
            raise RuntimeError(f"시험 자세 도달 실패 (남은 오차 {base_err:.3f} rad) — 계단 시험을 시작하지 않습니다.")

        t_origin = time.monotonic()
        settle_ticks = max(1, int(round(float(args.settle_s) / dt)))
        hold_ticks = max(3, int(round(float(args.hold_s) / dt)))

        # 2) 관절·크기별 계단 응답 반복
        for sid, (jname, jidx, delta) in enumerate(schedule):
            # 2a) 기준 자세 복귀 안정화
            settle_vals: list[float] = []
            for _ in range(settle_ticks):
                tick_start = time.monotonic()
                spin_drain(node, timeout_sec=0.01)
                if time.monotonic() - node.q_time > float(rn["joint_timeout_s"]):
                    raise RuntimeError("안정화 중 joint_states 타임아웃")
                node.send_pol(q_base, step_limit=node.max_jump)
                val = float(node.q_pol[jidx])
                settle_vals.append(val)
                recorded_rows.append([
                    round(time.monotonic() - t_origin, 4),
                    "settle",
                    sid,
                    jname,
                    round(delta, 5),
                    round(val, 5),
                    round(float(q_base[jidx]), 5),
                    round(val, 5),
                    *[round(float(v), 5) for v in node.q_pol],
                    f"{node.q_stamp:.6f}",
                    f"{node.cmd_stamp:.6f}",
                ])
                rem = dt - (time.monotonic() - tick_start)
                if rem > 0:
                    time.sleep(rem)

            # 현재 정지 각도(q_before) 기준으로 정확히 delta 만큼 계단 명령을 인가한다.
            q_before = float(np.median(settle_vals[-min(3, len(settle_vals)):]))
            lo, hi = float(kin.ranges[jidx, 0]), float(kin.ranges[jidx, 1])
            cmd_val = float(np.clip(q_before + delta, lo, hi))
            q_step_cmd = q_base.copy()
            q_step_cmd[jidx] = cmd_val

            node.get_logger().info(f"[{sid+1}/{len(schedule)}] {jname} delta={delta:+.3f} rad (q_before={q_before:+.4f} -> {cmd_val:+.4f})")
            for _ in range(hold_ticks):
                tick_start = time.monotonic()
                spin_drain(node, timeout_sec=0.01)
                if time.monotonic() - node.q_time > float(rn["joint_timeout_s"]):
                    raise RuntimeError("계단 시험 중 joint_states 타임아웃")
                node.send_pol(q_step_cmd, step_limit=node.max_jump)
                val = float(node.q_pol[jidx])
                recorded_rows.append([
                    round(time.monotonic() - t_origin, 4),
                    "step",
                    sid,
                    jname,
                    round(cmd_val - q_before, 5),
                    round(q_before, 5),
                    round(cmd_val, 5),
                    round(val, 5),
                    *[round(float(v), 5) for v in node.q_pol],
                    f"{node.q_stamp:.6f}",
                    f"{node.cmd_stamp:.6f}",
                ])
                rem = dt - (time.monotonic() - tick_start)
                if rem > 0:
                    time.sleep(rem)

    except KeyboardInterrupt:
        node.get_logger().warn("Ctrl+C 감지: 현재 자세를 유지하고 종료합니다.")
    finally:
        node.hold_current()
        if recorded_rows:
            with out_csv.open("w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(STEP_CSV_COLUMNS)
                w.writerows(recorded_rows)
            summary = analyze_step_csv(out_csv, move_thresh_rad=float(args.move_thresh))
            out_yaml.write_text(yaml.safe_dump(summary, sort_keys=False, allow_unicode=True), encoding="utf-8")
            print(f"\n저장 완료: {out_csv} ({len(recorded_rows)} rows)")
            print(f"요약 YAML: {out_yaml}")
            # 콘솔 요약은 steps 리스트 제외하고 간결히 출력
            brief = {k: v for k, v in summary.items() if k != "joints"}
            brief["joints"] = {
                jn: {k2: v2 for k2, v2 in jd.items() if k2 != "steps"}
                for jn, jd in summary["joints"].items()
            }
            print(yaml.safe_dump(brief, sort_keys=False, allow_unicode=True))
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
