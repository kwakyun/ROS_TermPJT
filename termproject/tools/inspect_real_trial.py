"""실물 시험 로그(logs/real/*.csv) 1초 자동 진단 도구.

실행: python3 -m tools.inspect_real_trial [path/to/trial.csv]
인자를 생략하면 logs/real/ 에서 가장 최근 CSV 파일을 자동으로 분석한다.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from pickplace.env import DEFAULT_MODEL, ROOT
from pickplace.kinematics import GRIPPER_INDEX, JOINT_NAMES, ROLL_INDEX, ArmKinematics


def configured_trim_max_rad(default: float = 0.14) -> float:
    """real/config/real.yaml 의 runner.trim_max_rad (읽기 실패 시 default)."""
    try:
        import yaml

        cfg = yaml.safe_load((ROOT / "real" / "config" / "real.yaml").read_text(encoding="utf-8"))
        val = float(cfg["runner"]["trim_max_rad"])
        return val if val > 0.0 else default
    except Exception:
        return default


def latest_trial_csv(log_dir: Path) -> Path:
    files = sorted(log_dir.glob("*.csv"), key=lambda p: p.stat().st_mtime)
    if not files:
        raise SystemExit(f"{log_dir} 에 CSV 로그가 없습니다.")
    return files[-1]


def analyze_trial(path: Path) -> dict:
    """실물 trial CSV를 분석해 진단 지표 딕셔너리를 반환한다."""
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    if not rows:
        raise SystemExit(f"{path} 가 비어 있습니다.")

    kin = ArmKinematics(DEFAULT_MODEL)
    ts = np.array([float(r["t"]) for r in rows])
    qs = np.array([[float(r[f"q_{n}"]) for n in JOINT_NAMES] for r in rows])
    tgs = np.array([[float(r[f"tgt_{n}"]) for n in JOINT_NAMES] for r in rows])
    vis = np.array([int(r["cube_visible"]) for r in rows])
    est = np.array([[float(r["est_x"]), float(r["est_y"]), float(r["est_z"])] for r in rows])
    ag = np.array([float(r["a_grip"]) for r in rows])
    gps = np.array([kin.fk(q)["grasp_point"] for q in qs])

    has_plan_a = "vision_frozen" in rows[0]
    has_trim5 = all(k in rows[0] for k in ("trim_pan", "trim_lift", "trim_elbow", "trim_wflex", "trim_wroll"))
    has_recovery = "recovery_state" in rows[0] and "recovery_count" in rows[0]
    frozen_cnt = sum(int(float(r["vision_frozen"])) for r in rows) if has_plan_a else 0
    hold_cnt = sum(int(float(r["hold_close"])) for r in rows) if has_plan_a else 0
    trim_lift_max = float(max(abs(float(r["trim_lift"])) for r in rows)) if has_plan_a else 0.0
    trim_elbow_max = float(max(abs(float(r["trim_elbow"])) for r in rows)) if has_plan_a else 0.0
    trim_pan_max = float(max(abs(float(r["trim_pan"])) for r in rows)) if has_trim5 else 0.0
    trim_wflex_max = float(max(abs(float(r["trim_wflex"])) for r in rows)) if has_trim5 else 0.0
    trim_wroll_max = float(max(abs(float(r["trim_wroll"])) for r in rows)) if has_trim5 else 0.0
    trim_5axis_max = {
        "pan": trim_pan_max,
        "lift": trim_lift_max,
        "elbow": trim_elbow_max,
        "wflex": trim_wflex_max,
        "wroll": trim_wroll_max,
    }
    recovery_states = ("OPEN", "LIFT_Z08", "MOVE_READY", "WAIT_DETECT")
    recovery_count_max = (
        max(int(float(r["recovery_count"])) for r in rows) if has_recovery else 0
    )
    recovery_state_ticks = (
        {st: sum(1 for r in rows if r["recovery_state"].strip() == st) for st in recovery_states}
        if has_recovery
        else {}
    )

    # 1) 유효 joint_states 갱신 Hz 추정 (초기 움직임 구간에서 실제 값이 변한 비율)
    dq_any = np.any(np.abs(np.diff(qs, axis=0)) > 1e-6, axis=1)
    active_end = min(len(dq_any), 200)
    mean_dt = float(np.median(np.diff(ts))) if len(ts) > 1 else 0.05
    loop_hz = 1.0 / max(mean_dt, 1e-6)
    active_changed_ratio = float(dq_any[:active_end].mean()) if active_end > 0 else 0.0
    eff_joint_hz = loop_hz * active_changed_ratio

    # 2) 가림 직전 추정 위치 이동량 (첫 연속 가시 블록)
    vis_idx = np.where(vis == 1)[0]
    drift_mm = 0.0
    if len(vis_idx) >= 2:
        # 첫 번째 가시 블록 끝 찾기
        end_k = vis_idx[0]
        for idx in vis_idx[1:]:
            if idx - end_k <= 4:
                end_k = idx
            else:
                break
        c_init = est[vis_idx[0], :2]
        c_last = est[end_k, :2]
        drift_mm = float(np.linalg.norm(c_last - c_init) * 1000.0)

    # 3) 접근 중 최소 높이 & wrist_roll 동작
    pre_close_idx = np.where(ag <= 0.0)[0]
    min_gp_z_mm = float(gps[pre_close_idx, 2].min() * 1000.0) if len(pre_close_idx) else float(gps[:, 2].min() * 1000.0)
    roll_cmd_max = float(np.max(np.abs(tgs[:, ROLL_INDEX] - qs[:, ROLL_INDEX])))
    roll_moved_ticks = int(np.sum(np.abs(np.diff(qs[:, ROLL_INDEX])) > 1e-4))

    # 4) 장기 정지(stall) 구간 검출 (3초 = 60스텝 이상 정지인데 명령 오차 > 0.02 rad)
    stall_secs = 0.0
    win = 60
    if len(rows) > win:
        for start in range(0, len(rows) - win, 10):
            seg_q = qs[start:start + win, :5]
            seg_t = tgs[start:start + win, :5]
            if float(np.max(np.std(seg_q, axis=0))) < 1e-4 and float(np.max(np.abs(np.mean(seg_t - seg_q, axis=0)))) > 0.02:
                stall_secs = max(stall_secs, float(ts[start + win - 1] - ts[start]))
        # tail window check
        seg_q = qs[-win:, :5]
        seg_t = tgs[-win:, :5]
        if float(np.max(np.std(seg_q, axis=0))) < 1e-4 and float(np.max(np.abs(np.mean(seg_t - seg_q, axis=0)))) > 0.02:
            stall_secs = max(stall_secs, float(ts[-1] - ts[-win]))

    # 5) 파지 구간 & 결과
    close_idx = int(np.argmax(ag > 0.0)) if np.any(ag > 0.0) else None
    grasp_info = None
    if close_idx is not None:
        g_start = float(qs[close_idx, GRIPPER_INDEX])
        post_end = min(len(rows), close_idx + 40)  # +2.0s
        g_after = float(np.min(qs[close_idx:post_end, GRIPPER_INDEX]))
        g_settle = float(qs[min(len(rows) - 1, close_idx + 25), GRIPPER_INDEX])
        xy_err_close_mm = float(np.linalg.norm(gps[close_idx, :2] - est[close_idx, :2]) * 1000.0)
        grasp_info = {
            "t": float(ts[close_idx]),
            "g_start": g_start,
            "g_settle": g_settle,
            "g_min": g_after,
            "xy_err_mm": xy_err_close_mm,
            "grasped_post": g_settle > -0.05,
        }

    return {
        "path": str(path),
        "rows": len(rows),
        "duration_s": float(ts[-1] - ts[0]) if len(ts) > 1 else 0.0,
        "vis_pct": float(vis.mean() * 100.0),
        "has_plan_a": has_plan_a,
        "has_trim5": has_trim5,
        "has_recovery": has_recovery,
        "frozen_cnt": frozen_cnt,
        "hold_cnt": hold_cnt,
        "trim_pan_max": trim_pan_max,
        "trim_lift_max": trim_lift_max,
        "trim_elbow_max": trim_elbow_max,
        "trim_wflex_max": trim_wflex_max,
        "trim_wroll_max": trim_wroll_max,
        "trim_5axis_max": trim_5axis_max,
        "recovery_count_max": recovery_count_max,
        "recovery_state_ticks": recovery_state_ticks,
        "eff_joint_hz": eff_joint_hz,
        "drift_mm": drift_mm,
        "min_gp_z_mm": min_gp_z_mm,
        "roll_cmd_max": roll_cmd_max,
        "roll_moved_ticks": roll_moved_ticks,
        "stall_secs": stall_secs,
        "grasp": grasp_info,
    }


def print_report(r: dict) -> None:
    print(f"=== 실물 로그 진단: {Path(r['path']).name} ({r['rows']} rows, {r['duration_s']:.1f}s) ===")
    print(f"1. 비전 검출율      : {r['vis_pct']:.1f}% | 가림 직전 추정 이동: {r['drift_mm']:.1f} mm"
          + (f" | freeze={r['frozen_cnt']}틱" if r["has_plan_a"] else " (구버전 로그)"))
    if r.get("has_trim5"):
        t5 = r["trim_5axis_max"]
        trim_str = (
            f" | trim max(pan={t5['pan']:.3f}, lift={t5['lift']:.3f}, elbow={t5['elbow']:.3f}, "
            f"wflex={t5['wflex']:.3f}, wroll={t5['wroll']:.3f})"
        )
    elif r["has_plan_a"]:
        trim_str = f" | trim max(lift={r['trim_lift_max']:.3f}, elbow={r['trim_elbow_max']:.3f})"
    else:
        trim_str = ""
    print(f"2. 관절 갱신/추종   : 실효 {r['eff_joint_hz']:.1f} Hz | 접근 최소 gp_z: {r['min_gp_z_mm']:.1f} mm{trim_str}")
    print(f"3. 손목/정지 점검   : wrist_roll 최대오차 {r['roll_cmd_max']:.3f} rad (이동 {r['roll_moved_ticks']}틱) | "
          f"장기정지(stall) {r['stall_secs']:.1f}s")
    if r["grasp"] is None:
        print("4. 파지 시도        : 없음 (a_grip > 0 미도달)")
    else:
        g = r["grasp"]
        status = "파지됨 (q_g > -0.05)" if g["grasped_post"] else "빈 닫힘 (q_g <= -0.05)"
        print(f"4. 파지 시도 (t={g['t']:.2f}s): {status} | 닫힘 시작 XY오차 {g['xy_err_mm']:.1f} mm | "
              f"q_g {g['g_start']:+.3f} → {g['g_settle']:+.3f} (min {g['g_min']:+.3f})"
              + (f" | hold_close={r['hold_cnt']}틱" if r["has_plan_a"] else ""))
    if r.get("has_recovery"):
        st = r["recovery_state_ticks"]
        print(
            f"5. 복구 상태 요약   : 발동 {r['recovery_count_max']}회 | "
            f"OPEN={st['OPEN']}틱, LIFT_Z08={st['LIFT_Z08']}틱, "
            f"MOVE_READY={st['MOVE_READY']}틱, WAIT_DETECT={st['WAIT_DETECT']}틱"
        )

    recs = []
    if r["drift_mm"] >= 4.0:
        recs.append(
            "가림 편향 ≥ 4 mm → real.yaml `min_area_px` 점검 또는 실제 편향 시작(0.034 m)에 맞춘 "
            "`freeze_vision_dist_m: 0.045~0.055` 조정 검토"
        )
    trim_cap = configured_trim_max_rad()
    if r["stall_secs"] >= 2.5 or (r["has_plan_a"] and r["trim_elbow_max"] >= 0.95 * trim_cap):
        recs.append(
            "서보 정지/트림 포화 → `trim_ki` 과적분 주의하며 현재 값 기준 점진 조정 "
            f"또는 `trim_max_rad`(현재 {trim_cap:.3f}) 를 {trim_cap * 1.25:.3f} 부근으로 소폭 상향 검토 "
            "(과거 0.14 에서는 x 2~6 mm 오버슈트 이력 주의)"
        )
    if r["roll_cmd_max"] > 0.04 and r["roll_moved_ticks"] == 0:
        recs.append("wrist_roll 0틱 무반응 → 단독 명령(`position: [0.5]`)으로 서보·arm_io 확인")
    if r["grasp"] is not None and not r["grasp"]["grasped_post"]:
        recs.append("빈 닫힘 실패 → 닫힘 시 밀림이면 `close_hold_q_rad: 0.16`, 위치 오차면 `detector.xy_offset_m` 보정")
    if r.get("has_recovery"):
        if r["recovery_count_max"] > 0:
            recs.append(
                f"복구 발동({r['recovery_count_max']}회) → `recovery_count` 발생 원인(빈 닫힘/stall) 및 "
                "`recovery_enabled`/`max_retries` 설정 점검"
            )
        elif r["stall_secs"] >= 2.5 or (r["grasp"] is not None and not r["grasp"]["grasped_post"]):
            recs.append(
                "복구 미발동(recovery_count=0) → real.yaml `recovery_enabled` 및 "
                "감지 임계치(`empty_close_detect_s`, `stall_detect_s`) 점검"
            )
    elif r["stall_secs"] >= 2.5 or (r["grasp"] is not None and not r["grasp"]["grasped_post"]):
        recs.append("구버전/복구 미포함 로그 → real.yaml `recovery_enabled: true` 적용 및 `recovery_count` 기록 여부 점검")
    if not recs:
        recs.append("특이 이상 신호 없음 — 목표 안착 위치 편차만 보이면 `detector.xy_offset_m`로 1줄 보정")
    print("→ 권장 조치:")
    for item in recs:
        print(f"   • {item}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("csv_path", nargs="?", default=None, help="진단할 logs/real/*.csv (생략 시 최신 파일)")
    args = ap.parse_args()
    p = Path(args.csv_path) if args.csv_path else latest_trial_csv(ROOT / "logs" / "real")
    if not p.is_absolute() and not p.exists():
        p = ROOT / p
    print_report(analyze_trial(p))


if __name__ == "__main__":
    main()
