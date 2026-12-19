"""실물 러너 로그(logs/real/*.csv) 오프라인 개방 루프 재생 + 재생 충실도 보고.

실물 러너(real/policy_runner.main)와 같은 설정 경로를 쓴다:
    run_config(정책) → select_runner_cfg(real.yaml runner, cfg)  # runner.by_approach.<approach> 블록 적용
                     → runner_ready_pose(cfg, kin, rn) → RealRunnerAdapter
기록된 (t, q_meas, cube_obs)를 틱마다 넣고 재생 액션과 로그 액션 차이(최대·p95)를 출력한다.
p95 가 --warn-p95(기본 0.01)를 넘으면 경고하고, --strict 이면 종료 코드 2.

정책 바인딩(AGENTS.md §3.1 D — 과거 로그는 그 로그의 정책 run_config 에 명시 바인딩):
  --run 을 주면 그 정책, 없으면 로그 파일명 날짜로 LOG_RUN_BINDINGS 에서 고른다. 등록되지 않은 날짜는
  --run 없이 실행하면 오류로 멈춘다(현재 real.yaml runner.run 으로 조용히 대체하지 않는다).
  큐브 xy_offset_m 은 탐지기(cube_detector)가 적용한 뒤 로그에 기록되므로 재생에 오프셋 인자는 필요 없다.
  recovery_state != POLICY 틱은 러너가 정책 어댑터를 부르지 않은 구간이라 건너뛰고, post_place 자동 복귀
  틱(정책 미호출)은 재생은 하되 충실도 통계에서 뺀다.

한계: 재생은 현재 작업 트리의 러너 코드·real.yaml 을 쓴다. 로그 당시 코드/설정과 다르면(예: 11/30 1일차)
충실도가 낮게 나오며, 그 경우 경고가 그 사실을 알린다.

실행 (termproject/):
    python -m tools.replay_real_log --csv logs/real/20261217_172015_trial7.csv --out reports/replay
    python -m tools.replay_real_log --csv logs/real/20261130_214814_trial1.csv \
        --run A_sym_v8 --config real/config/real.yaml --out reports/replay      # 1일차 Plan A 분석 포함
"""
from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402

from pickplace.controller import PolicyCore, approach_params  # noqa: E402
from pickplace.env import DEFAULT_MODEL, ROOT  # noqa: E402
from pickplace.evaluate import load_policy  # noqa: E402
from pickplace.kinematics import GRIPPER_INDEX, JOINT_NAMES, ArmKinematics  # noqa: E402
from real.policy_runner import RealRunnerAdapter, runner_ready_pose, select_runner_cfg  # noqa: E402

ACTION_KEYS = ("a_dx", "a_dy", "a_dz", "a_dyaw", "a_grip")
DEFAULT_WARN_P95 = 0.01

# 로그 날짜(파일명 YYYYMMDD) → 그날 실물 러너가 쓴 정책 run (docs/27 §2·§3, docs/37, logs/real/README_20261217.md).
# 12/11 은 여러 정책을 시험한 날이라 등록하지 않는다(--run 명시 필요).
LOG_RUN_BINDINGS = {
    "20261130": "A_sym_v8",
    "20261207": "A_sym_v8",
    "20261214": "A_front_p25_h1",
    "20261217": "A_front_p25_h1",
}


def _resolve_path(p: str | Path) -> Path:
    path = Path(p)
    return path if path.is_absolute() else ROOT / path


def _load_trial_rows(csv_path: Path) -> list[dict]:
    with csv_path.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise SystemExit(f"Empty CSV: {csv_path}")
    return rows


def resolve_run(csv_path: Path, run: str | None) -> str:
    """명시 --run 우선, 없으면 로그 날짜 바인딩. 둘 다 없으면 명확한 오류."""
    if run:
        return run
    m = re.match(r"(\d{8})_", csv_path.name)
    day = m.group(1) if m else None
    if day in LOG_RUN_BINDINGS:
        return LOG_RUN_BINDINGS[day]
    raise SystemExit(
        f"{csv_path.name}: 로그 날짜 {day!r} 의 정책 바인딩이 없습니다. --run <정책 run 이름> 을 명시하세요 "
        f"(등록된 날짜: {', '.join(sorted(LOG_RUN_BINDINGS))})."
    )


def load_stack(config_path: Path, run: str, which: str | None = None):
    """실물 러너 main() 과 같은 순서로 정책·runner 설정·IK·준비 자세를 만든다."""
    rcfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    run_dir = ROOT / "runs" / run
    cfg = yaml.safe_load((run_dir / "run_config.yaml").read_text(encoding="utf-8"))
    rn = select_runner_cfg(rcfg["runner"], cfg)
    model = load_policy(run_dir / f"policy_{which or rn['which']}.zip", cfg["training"]["algorithm"])
    c = cfg["control"]
    kin = ArmKinematics(DEFAULT_MODEL, iterations=c["ik_iterations"], damping=c["ik_damping"],
                        orientation_weight=c["ik_orientation_weight"])
    q_ready = runner_ready_pose(cfg, kin, rn)
    return cfg, rn, kin, model, q_ready


def _run_replay(rows: list[dict], cfg: dict, kin: ArmKinematics, model, q_ready: np.ndarray, rn_cfg: dict,
                max_t: float | None = None) -> list[dict]:
    """Run RealRunnerAdapter step-by-step over recorded (t, q_meas, cube_obs).

    recovery_state != POLICY 틱은 러너가 어댑터를 호출하지 않았으므로 건너뛴다(1일차 로그는 열 없음 = POLICY)."""
    core = PolicyCore(cfg, kin, model)
    adapter = RealRunnerAdapter(core, kin, q_ready, rn_cfg)
    adapter.reset()

    out_rows: list[dict] = []
    for idx, r in enumerate(rows):
        t = float(r["t"])
        if max_t is not None and t > max_t:
            break
        if (r.get("recovery_state") or "POLICY") != "POLICY":
            continue
        q_meas = np.array([float(r[f"q_{n}"]) for n in JOINT_NAMES], dtype=float)
        vis = int(r["cube_visible"])
        cxy = np.array([float(r["cube_x"]), float(r["cube_y"])], dtype=float) if vis == 1 else None
        cyaw = float(r["cube_yaw"]) if vis == 1 else None

        q_cmd, q_target, action, info, meta = adapter.step(t, q_meas, cxy, cyaw)

        log_action = np.array([float(r[k]) for k in ACTION_KEYS], dtype=float)
        log_est = np.array([float(r["est_x"]), float(r["est_y"]), float(r["est_z"])], dtype=float)
        log_tgt = np.array([float(r[f"tgt_{n}"]) for n in JOINT_NAMES], dtype=float)
        log_pg = r.get("policy_a_grip")

        gp = info["grasp_point"]
        rep_tgt_gp = kin.fk(q_target)["grasp_point"]
        rep_cmd_gp = kin.fk(q_cmd)["grasp_point"]
        log_tgt_gp = kin.fk(log_tgt)["grasp_point"]
        q_trim = np.asarray(meta["q_trim"], dtype=float)
        cmd_err_arm = q_cmd[:5] - q_meas[:5]

        out_rows.append({
            "step": idx,
            "t": t,
            "vis": vis,
            "cxy": cxy,
            "q_meas": q_meas,
            "policy_tick": "obs" in info,  # False = post_place 자동 복귀(정책 미호출)
            "vision_frozen": bool(meta["vision_frozen"]),
            "hold_close": bool(meta["hold_close"]),
            "q_trim": q_trim[:5].copy(),
            "rep_action": np.asarray(action, dtype=float),
            "log_action": log_action,
            "rep_policy_grip": float(meta.get("policy_a_grip", action[4])),
            "log_policy_grip": None if log_pg in (None, "") else float(log_pg),
            "rep_est": np.asarray(info["cube_est"], dtype=float),
            "log_est": log_est,
            "rep_q_target": np.asarray(q_target, dtype=float),
            "rep_q_cmd": np.asarray(q_cmd, dtype=float),
            "log_tgt": log_tgt,
            "gp": gp,
            "rep_tgt_gp": rep_tgt_gp,
            "rep_cmd_gp": rep_cmd_gp,
            "log_tgt_gp": log_tgt_gp,
            "cmd_err_arm": cmd_err_arm,
            "action_diff": np.abs(np.asarray(action, dtype=float) - log_action),
        })
    return out_rows


def replay_fidelity(records: list[dict], n_rows: int) -> dict:
    """정책 호출 틱의 |재생 액션 − 로그 액션| (틱별 5축 최대) 통계."""
    pol = [r for r in records if r["policy_tick"]]
    if not pol:
        raise SystemExit("재생된 정책 틱이 없습니다 (POLICY 상태 행 없음 또는 --seconds 가 너무 짧음).")
    a = np.array([float(np.max(r["action_diff"])) for r in pol])
    g = np.array([abs(r["rep_action"][4] - r["log_action"][4]) for r in pol])
    tgt = np.array([float(np.max(np.abs(r["rep_q_target"] - r["log_tgt"]))) for r in pol])
    est = np.array([float(np.max(np.abs(r["rep_est"][:2] - r["log_est"][:2]))) for r in pol])
    pg = [abs(r["rep_policy_grip"] - r["log_policy_grip"]) for r in pol if r["log_policy_grip"] is not None]
    worst = int(np.argmax(a))
    out = {
        "n_log_rows": n_rows,
        "n_replayed": len(records),
        "n_policy_ticks": len(pol),
        "action_diff_max": float(a.max()),
        "action_diff_p95": float(np.percentile(a, 95)),
        "action_diff_median": float(np.median(a)),
        "a_grip_diff_max": float(g.max()),
        "a_grip_diff_p95": float(np.percentile(g, 95)),
        "q_target_diff_max_rad": float(tgt.max()),
        "est_xy_diff_max_m": float(est.max()),
        "worst_t": float(pol[worst]["t"]),
        "worst_dim": ACTION_KEYS[int(np.argmax(pol[worst]["action_diff"]))],
    }
    if pg:
        out["policy_a_grip_diff_max"] = float(np.max(pg))
        out["policy_a_grip_diff_p95"] = float(np.percentile(pg, 95))
    return out


def print_fidelity(name: str, run: str, approach: str, fid: dict, warn_p95: float) -> bool:
    """충실도 출력. p95 가 임계를 넘으면 경고 후 False."""
    print(f"[fidelity] {name}: run={run} approach={approach} policy_ticks={fid['n_policy_ticks']}"
          f" (replayed {fid['n_replayed']}/{fid['n_log_rows']} rows)")
    print(f"  |replay-log action| (per-tick max over {len(ACTION_KEYS)} dims): max={fid['action_diff_max']:.4f} "
          f"p95={fid['action_diff_p95']:.4f} median={fid['action_diff_median']:.5f} "
          f"(worst t={fid['worst_t']:.3f}s dim={fid['worst_dim']})")
    line = f"  a_grip: max={fid['a_grip_diff_max']:.4f} p95={fid['a_grip_diff_p95']:.4f}"
    if "policy_a_grip_diff_max" in fid:
        line += f" | policy_a_grip: max={fid['policy_a_grip_diff_max']:.4f} p95={fid['policy_a_grip_diff_p95']:.4f}"
    print(line)
    print(f"  max |q_target diff|={fid['q_target_diff_max_rad']:.4f} rad, max |est_xy diff|={fid['est_xy_diff_max_m'] * 1000:.2f} mm")
    ok = fid["action_diff_p95"] <= warn_p95
    if not ok:
        print(f"WARNING: replay fidelity low — action diff p95 {fid['action_diff_p95']:.4f} > {warn_p95:g}. "
              f"현재 러너 코드·real.yaml·정책({run})이 로그 당시와 다를 수 있습니다(--run/--config 확인).",
              file=sys.stderr)
    return ok


def _save_replay_csv(out_csv: Path, records: list[dict]) -> None:
    fieldnames = [
        "t", "cube_visible", "cube_x", "cube_y",
        "vision_frozen", "hold_close",
        "q_trim_0", "q_trim_1", "q_trim_2", "q_trim_3", "q_trim_4",
        "rep_a_dx", "rep_a_dy", "rep_a_dz", "rep_a_dyaw", "rep_a_grip",
        "log_a_dx", "log_a_dy", "log_a_dz", "log_a_dyaw", "log_a_grip",
        "rep_est_x", "rep_est_y", "log_est_x", "log_est_y",
        "gp_x", "gp_y", "gp_z",
        "rep_tgt_gp_x", "log_tgt_gp_x", "rep_cmd_gp_x",
        "q_gripper",
        "cmd_minus_meas_lift", "cmd_minus_meas_elbow", "cmd_minus_meas_max_arm",
        "action_diff_max",
    ]
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for rec in records:
            qt = rec["q_trim"]
            ra = rec["rep_action"]
            la = rec["log_action"]
            ce = rec["cmd_err_arm"]
            cxy = rec["cxy"]
            w.writerow({
                "t": f"{rec['t']:.3f}",
                "cube_visible": rec["vis"],
                "cube_x": "" if cxy is None else f"{cxy[0]:.4f}",
                "cube_y": "" if cxy is None else f"{cxy[1]:.4f}",
                "vision_frozen": int(rec["vision_frozen"]),
                "hold_close": int(rec["hold_close"]),
                "q_trim_0": f"{qt[0]:.5f}",
                "q_trim_1": f"{qt[1]:.5f}",
                "q_trim_2": f"{qt[2]:.5f}",
                "q_trim_3": f"{qt[3]:.5f}",
                "q_trim_4": f"{qt[4]:.5f}",
                "rep_a_dx": f"{ra[0]:.5f}",
                "rep_a_dy": f"{ra[1]:.5f}",
                "rep_a_dz": f"{ra[2]:.5f}",
                "rep_a_dyaw": f"{ra[3]:.5f}",
                "rep_a_grip": f"{ra[4]:.5f}",
                "log_a_dx": f"{la[0]:.3f}",
                "log_a_dy": f"{la[1]:.3f}",
                "log_a_dz": f"{la[2]:.3f}",
                "log_a_dyaw": f"{la[3]:.3f}",
                "log_a_grip": f"{la[4]:.3f}",
                "rep_est_x": f"{rec['rep_est'][0]:.5f}",
                "rep_est_y": f"{rec['rep_est'][1]:.5f}",
                "log_est_x": f"{rec['log_est'][0]:.4f}",
                "log_est_y": f"{rec['log_est'][1]:.4f}",
                "gp_x": f"{rec['gp'][0]:.5f}",
                "gp_y": f"{rec['gp'][1]:.5f}",
                "gp_z": f"{rec['gp'][2]:.5f}",
                "rep_tgt_gp_x": f"{rec['rep_tgt_gp'][0]:.5f}",
                "log_tgt_gp_x": f"{rec['log_tgt_gp'][0]:.5f}",
                "rep_cmd_gp_x": f"{rec['rep_cmd_gp'][0]:.5f}",
                "q_gripper": f"{rec['q_meas'][GRIPPER_INDEX]:.4f}",
                "cmd_minus_meas_lift": f"{ce[1]:.5f}",
                "cmd_minus_meas_elbow": f"{ce[2]:.5f}",
                "cmd_minus_meas_max_arm": f"{float(np.max(np.abs(ce))):.5f}",
                "action_diff_max": f"{float(np.max(rec['action_diff'])):.6f}",
            })


def _shade_mask(ax, t: np.ndarray, mask: np.ndarray, color: str, alpha: float, label: str) -> None:
    if not np.any(mask):
        return
    dt = float(np.median(np.diff(t))) if len(t) > 1 else 0.05
    labeled = False
    in_seg = False
    start = 0.0
    for i, m in enumerate(mask):
        if m and not in_seg:
            start = t[i] - 0.5 * dt
            in_seg = True
        elif not m and in_seg:
            end = t[i - 1] + 0.5 * dt
            ax.axvspan(start, end, color=color, alpha=alpha, label=None if labeled else label)
            labeled = True
            in_seg = False
    if in_seg:
        ax.axvspan(start, t[-1] + 0.5 * dt, color=color, alpha=alpha, label=None if labeled else label)


def _plot_timeline(out_png: Path, title: str, records: list[dict], rn_cfg: dict) -> None:
    t = np.array([r["t"] for r in records])
    vis = np.array([r["vis"] for r in records], dtype=bool)
    cx = np.array([np.nan if r["cxy"] is None else r["cxy"][0] for r in records])
    rep_est_x = np.array([r["rep_est"][0] for r in records])
    log_est_x = np.array([r["log_est"][0] for r in records])
    gp_x = np.array([r["gp"][0] for r in records])
    rep_tgt_gp_x = np.array([r["rep_tgt_gp"][0] for r in records])
    frozen = np.array([r["vision_frozen"] for r in records], dtype=bool)
    hold = np.array([r["hold_close"] for r in records], dtype=bool)
    q_grip = np.array([r["q_meas"][GRIPPER_INDEX] for r in records])
    rep_ag = np.array([r["rep_action"][4] for r in records])
    log_ag = np.array([r["log_action"][4] for r in records])
    trim_lift = np.array([r["q_trim"][1] for r in records])
    trim_elbow = np.array([r["q_trim"][2] for r in records])
    cmd_err_max = np.array([np.max(np.abs(r["cmd_err_arm"])) for r in records])
    act_diff_max = np.array([np.max(r["action_diff"]) for r in records])

    fig, axes = plt.subplots(4, 1, figsize=(12, 11), sharex=True)

    # Panel 1: Visibility, detected x, est x, gp_x, freeze/hold intervals
    ax = axes[0]
    _shade_mask(ax, t, frozen, "tab:cyan", 0.22, "vision_frozen")
    _shade_mask(ax, t, hold, "tab:orange", 0.22, "hold_close")
    ax.plot(t[vis], cx[vis], ".", color="tab:green", markersize=4, label="cube_x (visible)")
    ax.plot(t, log_est_x, "--", color="tab:red", lw=1.4, label="log est_x")
    ax.plot(t, rep_est_x, "-", color="tab:blue", lw=1.6, label="replay est_x")
    ax.plot(t, gp_x, "-", color="0.35", lw=1.2, label="actual gp_x")
    ax.plot(t, rep_tgt_gp_x, ":", color="tab:purple", lw=1.2, label="replay tgt gp_x")
    ax.axhline(0.303, color="0.6", ls=":", lw=0.8)
    # Visibility strip at bottom of panel 1
    y0, y1 = ax.get_ylim()
    vis_y = y0 + 0.03 * (y1 - y0)
    ax.scatter(t[vis], np.full(np.sum(vis), vis_y), s=6, color="tab:green", marker="s", label="visible=1")
    ax.set_ylabel("X [m]")
    ax.set_title(f"{title} - Plan A Open-Loop Replay Timeline")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left", ncol=4, fontsize=8)

    # Panel 2: Gripper and closing hold
    ax = axes[1]
    _shade_mask(ax, t, frozen, "tab:cyan", 0.22, "vision_frozen")
    _shade_mask(ax, t, hold, "tab:orange", 0.22, "hold_close")
    ax.plot(t, q_grip, "-", color="black", lw=1.5, label="q_gripper (policy)")
    ax.plot(t, log_ag, "--", color="tab:red", lw=1.2, label="log a_grip")
    ax.plot(t, rep_ag, "-", color="tab:blue", lw=1.2, label="replay a_grip")
    if rn_cfg.get("close_hold_q_rad") is not None:
        ax.axhline(float(rn_cfg["close_hold_q_rad"]), color="tab:orange", ls="--", lw=1.0,
                   label=f"close_hold_q={rn_cfg['close_hold_q_rad']}")
    ax.axhline(0.0, color="0.6", ls=":", lw=0.8)
    ax.set_ylabel("Gripper / Action")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right", ncol=3, fontsize=8)

    # Panel 3: Trim (lift, elbow) & max |q_cmd - q_meas|
    ax = axes[2]
    _shade_mask(ax, t, frozen, "tab:cyan", 0.15, "vision_frozen")
    _shade_mask(ax, t, hold, "tab:orange", 0.15, "hold_close")
    ax.plot(t, trim_lift, "-", color="tab:blue", lw=1.5, label="q_trim[1] (lift)")
    ax.plot(t, trim_elbow, "-", color="tab:red", lw=1.5, label="q_trim[2] (elbow)")
    ax.plot(t, cmd_err_max, "--", color="tab:purple", lw=1.3, label="max |q_cmd[:5] - q_meas[:5]|")
    ax.axhline(0.04, color="0.5", ls="--", lw=0.9, label="0.04 rad")
    ax.axhline(0.06, color="0.3", ls=":", lw=0.9, label="0.06 rad")
    ax.axhline(float(rn_cfg.get("trim_max_rad", 0.14)), color="tab:brown", ls="-.", lw=0.9,
               label=f"trim_max={rn_cfg.get('trim_max_rad', 0.14)}")
    ax.set_ylabel("Trim / Err [rad]")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left", ncol=3, fontsize=8)

    # Panel 4: Action parity (replay vs log)
    ax = axes[3]
    _shade_mask(ax, t, frozen, "tab:cyan", 0.22, "vision_frozen")
    _shade_mask(ax, t, hold, "tab:orange", 0.22, "hold_close")
    ax.plot(t, act_diff_max, "-", color="tab:green", lw=1.4, label="max |replay_action - log_action|")
    ax.axhline(1e-3, color="0.5", ls="--", lw=0.9, label="CSV rounding tol (1e-3)")
    ax.set_ylabel("Action Diff")
    ax.set_xlabel("t [s]")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left", fontsize=8)

    plt.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def _contiguous_segments(mask: list[bool]) -> list[tuple[int, int]]:
    segs: list[tuple[int, int]] = []
    start = None
    for i, m in enumerate(mask):
        if m and start is None:
            start = i
        elif not m and start is not None:
            segs.append((start, i - 1))
            start = None
    if start is not None:
        segs.append((start, len(mask) - 1))
    return segs


def _measure_stall_trim_steps(rows: list[dict], cfg: dict, kin: ArmKinematics, model, q_ready: np.ndarray,
                              rn_cfg: dict, start_idx: int) -> dict:
    """Measure trim ramp steps starting from q_trim=0 at stall onset start_idx."""
    core = PolicyCore(cfg, kin, model)
    adapter = RealRunnerAdapter(core, kin, q_ready, rn_cfg)
    adapter.reset()
    cmd_004 = cmd_006 = trim_004 = trim_006 = None
    for idx, r in enumerate(rows):
        if (r.get("recovery_state") or "POLICY") != "POLICY":
            continue
        t = float(r["t"])
        q_meas = np.array([float(r[f"q_{n}"]) for n in JOINT_NAMES], dtype=float)
        vis = int(r["cube_visible"])
        cxy = np.array([float(r["cube_x"]), float(r["cube_y"])], dtype=float) if vis == 1 else None
        cyaw = float(r["cube_yaw"]) if vis == 1 else None
        if idx == start_idx:
            adapter.q_trim[:] = 0.0
            adapter.q_exp_prev = None
        q_cmd, _, _, _, meta = adapter.step(t, q_meas, cxy, cyaw)
        if idx >= start_idx:
            step_n = idx - start_idx
            err_max = float(np.max(np.abs(q_cmd[:5] - q_meas[:5])))
            trim_max = float(np.max(np.abs(meta["q_trim"][:5])))
            if cmd_004 is None and err_max >= 0.04:
                cmd_004 = (step_n, t, err_max)
            if cmd_006 is None and err_max >= 0.06:
                cmd_006 = (step_n, t, err_max)
            if trim_004 is None and trim_max >= 0.04:
                trim_004 = (step_n, t, trim_max)
            if trim_006 is None and trim_max >= 0.06:
                trim_006 = (step_n, t, trim_max)
    return {"cmd_004": cmd_004, "cmd_006": cmd_006, "trim_004": trim_004, "trim_006": trim_006}


def _summarize(name: str, rows: list[dict], base_records: list[dict], plan_records: list[dict],
               cfg: dict, kin: ArmKinematics, model, q_ready: np.ndarray, rn_cfg: dict) -> None:
    print(f"\n==================== {name} ====================")

    # Q5: Parity check
    base_act_diff = np.array([np.max(r["action_diff"]) for r in base_records])
    base_tgt_diff = np.array([np.max(np.abs(r["rep_q_target"] - r["log_tgt"])) for r in base_records])
    base_est_diff = np.array([np.max(np.abs(r["rep_est"] - r["log_est"])) for r in base_records])
    max_i = int(base_act_diff.argmax())
    max_dim = ACTION_KEYS[int(np.argmax(base_records[max_i]["action_diff"]))]
    print(f"[Q5] Baseline (Plan A OFF) full-log parity (n={len(base_records)}):")
    print(f"  action_diff: mean={base_act_diff.mean():.6f}, median={np.median(base_act_diff):.6f}, "
          f"p95={np.percentile(base_act_diff, 95):.6f}, max={base_act_diff.max():.6f} "
          f"(step {max_i}, t={base_records[max_i]['t']:.3f}s, dim={max_dim})")
    print(f"  max |q_target_diff| = {base_tgt_diff.max():.6f} rad | max |est_diff| = {base_est_diff.max():.6f} m")

    frozen_idx = [i for i, r in enumerate(plan_records) if r["vision_frozen"]]
    first_freeze = frozen_idx[0] if frozen_idx else None
    pre_freeze = plan_records[:first_freeze] if first_freeze is not None else plan_records
    pre_act_diff = np.array([np.max(r["action_diff"]) for r in pre_freeze]) if pre_freeze else np.array([0.0])
    off_idx = [i for i, r in enumerate(plan_records) if not r["vision_frozen"]]
    off_act_diff = np.array([np.max(plan_records[i]["action_diff"]) for i in off_idx])
    print("[Q5] Plan A replay parity:")
    print(f"  pre-freeze steps (0..{(first_freeze - 1) if first_freeze is not None else len(plan_records) - 1}, n={len(pre_freeze)}): "
          f"median={np.median(pre_act_diff):.6f}, max={pre_act_diff.max():.6f}")
    print(f"  all vision_frozen=False steps (n={len(off_idx)}): max |action_diff| = {off_act_diff.max():.6f} "
          f"(post-freeze steps differ because replay keeps frozen est_xy while log absorbed biased detections)")
    resync_idx = [i for i, r in enumerate(plan_records)
                  if not r["vision_frozen"] and r["t"] > 20.0
                  and float(np.max(np.abs(r["rep_est"][:2] - r["log_est"][:2]))) < 1e-4]
    if resync_idx:
        rs_diff = np.array([np.max(plan_records[i]["action_diff"]) for i in resync_idx])
        print(f"  post-20s re-synced est steps (n={len(resync_idx)}, t={plan_records[resync_idx[0]]['t']:.3f}..{plan_records[resync_idx[-1]]['t']:.3f}s): "
              f"max |action_diff| = {rs_diff.max():.6f}")

    # Q1: Freeze onset & frozen xy
    print("[Q1] Vision freeze:")
    bias_onset = next((r for r in plan_records if r["vis"] == 1 and r["cxy"][0] >= 0.3040), None)
    if bias_onset is not None:
        print(f"  log bias onset (cube_x >= 0.3040): step={bias_onset['step']}, t={bias_onset['t']:.3f}s, "
              f"cube_x={bias_onset['cxy'][0]:.4f}m, log_est_max_x={max(r['log_est'][0] for r in plan_records[:150]):.4f}m")
    if first_freeze is None:
        print("  vision_frozen NEVER activated")
    else:
        freeze_segs = _contiguous_segments([r["vision_frozen"] for r in plan_records])
        r0 = plan_records[first_freeze]
        dist0 = float(np.linalg.norm(r0["gp"][:2] - r0["rep_est"][:2]))
        print(f"  first freeze: step={first_freeze}, t={r0['t']:.3f}s, frozen_xy=({r0['rep_est'][0]:.5f}, {r0['rep_est'][1]:.5f}), "
              f"gp_z={r0['gp'][2]:.5f}m, xy_dist={dist0*1000:.2f}mm, total_frozen_ticks={len(frozen_idx)}")
        for s0, s1 in freeze_segs:
            print(f"    freeze segment: steps {s0}..{s1} (n={s1-s0+1}), t={plan_records[s0]['t']:.3f}..{plan_records[s1]['t']:.3f}s, "
                  f"est_xy=({plan_records[s0]['rep_est'][0]:.4f}, {plan_records[s0]['rep_est'][1]:.4f})")

    # Q2: Closing start comparison
    print("[Q2] Closing onset (a_grip > 0):")
    log_close_idx = next((i for i, r in enumerate(plan_records) if r["log_action"][4] > 0.0), None)
    rep_close_idx = next((i for i, r in enumerate(plan_records) if r["rep_action"][4] > 0.0), None)
    for label, idx in (("log a_grip>0", log_close_idx), ("replay a_grip>0", rep_close_idx)):
        if idx is None:
            print(f"  {label}: NEVER")
        else:
            r = plan_records[idx]
            print(f"  {label}: step={idx}, t={r['t']:.3f}s | "
                  f"log_est_x={r['log_est'][0]:.4f}, rep_est_x={r['rep_est'][0]:.4f} | "
                  f"gp_x={r['gp'][0]:.4f}, log_tgt_gp_x={r['log_tgt_gp'][0]:.4f}, rep_tgt_gp_x={r['rep_tgt_gp'][0]:.4f} | "
                  f"log_a={np.round(r['log_action'], 3).tolist()}, rep_a={np.round(r['rep_action'], 3).tolist()}")

    # Q3: close_hold prevention
    print("[Q3] close_hold behavior:")
    hold_segs = _contiguous_segments([r["hold_close"] for r in plan_records])
    if not hold_segs:
        print("  hold_close NEVER activated")
    else:
        for seg_i, (i0, i1) in enumerate(hold_segs):
            r_start = plan_records[i0]
            r_end = plan_records[i1]
            held_fk_x = float(kin.fk(r_start["rep_q_target"])["grasp_point"][0])
            actual_x_start = float(r_start["gp"][0])
            actual_x_end = float(r_end["gp"][0])
            actual_x_max_hold = float(max(plan_records[i]["gp"][0] for i in range(i0, i1 + 1)))
            rel_t = plan_records[i1 + 1]["t"] if i1 + 1 < len(plan_records) else r_end["t"]
            rel_qg = plan_records[i1 + 1]["q_meas"][GRIPPER_INDEX] if i1 + 1 < len(plan_records) else r_end["q_meas"][GRIPPER_INDEX]
            print(f"  hold_close seg#{seg_i+1}: steps {i0}..{i1} (n={i1-i0+1}), t={r_start['t']:.3f}s..{r_end['t']:.3f}s "
                  f"(release at t={rel_t:.3f}s, q_g={rel_qg:.4f})")
            print(f"    held arm FK x = {held_fk_x:.5f}m | actual gp_x: {actual_x_start:.5f}m -> {actual_x_end:.5f}m "
                  f"(max={actual_x_max_hold:.5f}m)")
            print(f"    prevented advance during hold = {(actual_x_max_hold - actual_x_start)*1000:.2f} mm "
                  f"(vs held FK x: {(actual_x_max_hold - held_fk_x)*1000:.2f} mm)")

    for t_lo, t_hi in ((6.0, 7.6), (5.8, 7.0)):
        win = [r for r in plan_records if t_lo <= r["t"] <= t_hi]
        if win:
            x0, x1, xmax = win[0]["gp"][0], win[-1]["gp"][0], max(r["gp"][0] for r in win)
            print(f"  window [{t_lo:.1f}, {t_hi:.1f}]s: gp_x {x0:.5f}->{x1:.5f}m (max={xmax:.5f}m, "
                  f"end-start={(x1-x0)*1000:.2f}mm, max-start={(xmax-x0)*1000:.2f}mm)")

    # Q4: trim growth during stall
    print("[Q4] Trim growth:")
    for thr in (0.04, 0.06):
        idx_trim = next((i for i, r in enumerate(plan_records) if float(np.max(np.abs(r["q_trim"]))) >= thr), None)
        print(f"  overall |q_trim| >= {thr:.2f} rad: "
              + (f"step={idx_trim}, t={plan_records[idx_trim]['t']:.3f}s" if idx_trim is not None else "NEVER"))

    qs = np.array([r["q_meas"][:5] for r in plan_records])
    dq = np.max(np.abs(np.diff(qs, axis=0)), axis=1)
    stall_start = None
    start_search = log_close_idx if log_close_idx is not None else 0
    for i in range(start_search, len(dq) - 20):
        if np.all(dq[i:i + 20] < 1e-4):
            stall_start = i
            break
    # Also check from t >= 7.6s (trial1 stall onset after close)
    t76_idx = next((i for i, r in enumerate(plan_records) if r["t"] >= 7.6), None)
    for label, s_idx in (("t>=7.6s", t76_idx), ("arm_freeze_stall", stall_start)):
        if s_idx is None:
            continue
        rs = plan_records[s_idx]
        lift_004 = next((i for i in range(s_idx, len(plan_records))
                         if abs(plan_records[i]["cmd_err_arm"][1]) >= 0.04), None)
        lift_006 = next((i for i in range(s_idx, len(plan_records))
                         if abs(plan_records[i]["cmd_err_arm"][1]) >= 0.06), None)
        elbow_004 = next((i for i in range(s_idx, len(plan_records))
                          if abs(plan_records[i]["cmd_err_arm"][2]) >= 0.04), None)
        elbow_006 = next((i for i in range(s_idx, len(plan_records))
                          if abs(plan_records[i]["cmd_err_arm"][2]) >= 0.06), None)
        iso = _measure_stall_trim_steps(rows, cfg, kin, model, q_ready, rn_cfg, plan_records[s_idx]["step"])
        print(f"  from {label} (step={s_idx}, t={rs['t']:.3f}s): "
              f"q_trim={np.round(rs['q_trim'], 4).tolist()}, max|q_cmd-q_meas|={np.max(np.abs(rs['cmd_err_arm'])):.4f}")
        print(f"    continuous lift |cmd-meas|>=0.04/0.06: "
              f"{(lift_004-s_idx) if lift_004 is not None else 'NEVER'}/"
              f"{(lift_006-s_idx) if lift_006 is not None else 'NEVER'} steps | "
              f"elbow: {(elbow_004-s_idx) if elbow_004 is not None else 'NEVER'}/"
              f"{(elbow_006-s_idx) if elbow_006 is not None else 'NEVER'} steps")
        print(f"    isolated (q_trim reset=0 at {rs['t']:.3f}s): "
              f"|cmd-meas|>=0.04 in {iso['cmd_004'][0] if iso['cmd_004'] else 'NEVER'} steps, "
              f">=0.06 in {iso['cmd_006'][0] if iso['cmd_006'] else 'NEVER'} steps | "
              f"|q_trim|>=0.04 in {iso['trim_004'][0] if iso['trim_004'] else 'NEVER'} steps, "
              f">=0.06 in {iso['trim_006'][0] if iso['trim_006'] else 'NEVER'} steps")
    max_trim = np.max(np.abs([r["q_trim"] for r in plan_records]), axis=0)
    print(f"  max |q_trim[0..4]| over trial = {np.round(max_trim, 4).tolist()}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Offline open-loop replay of a real runner trial CSV + fidelity report.")
    ap.add_argument("--csv", required=True, help="Path to real trial CSV (e.g., logs/real/20261217_172015_trial7.csv)")
    ap.add_argument("--run", default=None,
                    help="Policy run name under runs/ (default: bound by log date, LOG_RUN_BINDINGS)")
    ap.add_argument("--which", default=None, help="Policy checkpoint (default: real.yaml runner.which)")
    ap.add_argument("--config", default="real/config/real.yaml", help="Path to real.yaml")
    ap.add_argument("--out", default="reports/replay", help="Output directory for *_replay.csv and *_timeline.png")
    ap.add_argument("--seconds", type=float, default=None, help="Replay only the first N seconds of the log")
    ap.add_argument("--warn-p95", type=float, default=DEFAULT_WARN_P95,
                    help=f"Warn when action diff p95 exceeds this (default {DEFAULT_WARN_P95})")
    ap.add_argument("--strict", action="store_true", help="Exit with code 2 when the fidelity warning fires")
    ap.add_argument("--plan-a-analysis", choices=("auto", "on", "off"), default="auto",
                    help="Day-1 Plan A Q1–Q5 analysis (auto = on for down-approach policies)")
    ap.add_argument("--no-plot", action="store_true", help="Skip *_replay.csv / *_timeline.png outputs")
    args = ap.parse_args()

    csv_path = _resolve_path(args.csv)
    cfg_path = _resolve_path(args.config)
    run = resolve_run(csv_path, args.run)
    cfg, rn, kin, model, q_ready = load_stack(cfg_path, run, args.which)
    approach = approach_params(cfg)["approach"]

    rows = _load_trial_rows(csv_path)
    plan_records = _run_replay(rows, cfg, kin, model, q_ready, rn, max_t=args.seconds)
    stem = csv_path.stem
    fid = replay_fidelity(plan_records, len(rows))
    ok = print_fidelity(stem, run, approach, fid, args.warn_p95)

    if not args.no_plot:
        out_dir = _resolve_path(args.out)
        out_dir.mkdir(parents=True, exist_ok=True)
        out_csv = out_dir / f"{stem}_replay.csv"
        out_png = out_dir / f"{stem}_timeline.png"
        _save_replay_csv(out_csv, plan_records)
        _plot_timeline(out_png, stem, plan_records, rn)

    plan_a = args.plan_a_analysis == "on" or (args.plan_a_analysis == "auto" and approach == "down")
    if plan_a:
        # 1일차 Plan A 비교: 같은 (접근 방식별) runner 설정에서 Plan A 보정만 끈 기준선
        rn_base = dict(rn, trim_ki=0.0, freeze_vision_dist_m=0.0, close_hold_q_rad=None)
        base_records = _run_replay(rows, cfg, kin, model, q_ready, rn_base, max_t=args.seconds)
        _summarize(stem, rows, base_records, plan_records, cfg, kin, model, q_ready, rn)
    if not args.no_plot:
        print(f"\nSaved: {out_csv}\nSaved: {out_png}")
    if args.strict and not ok:
        sys.exit(2)


if __name__ == "__main__":
    main()
