"""W8 — 12/17 실물 '범위 안 빈 닫힘' 원인 진단 (읽기 전용 · ROS·로봇 불필요).

termproject/ 에서:
    python3 reports/real_inrange/empty_close_diag.py replay   # 1) 재생 충실도 (RealRunnerAdapter, 닫힘 틱까지)
    python3 reports/real_inrange/empty_close_diag.py sweep    # 2) 운동학 폐루프 롤아웃 + 입력 항목 스윕
    python3 reports/real_inrange/empty_close_diag.py sim --seeds 0 1 2 3 4 --jobs 3   # 3) MuJoCo 재현

정의(analyze_real_failures_1217 과 같음): Δ = 관측 큐브(오프셋 포함) − FK 그립점(관측 q). Δx>0 = 짧음, Δy>0 = 그립점이 −Y 쪽.
대상: 카메라 기울어짐 제외 · 관측 x ≤ 0.330 · 첫 닫힘이 있는 회차(빈 닫힘 9 + 파지 성공 첫 닫힘).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from pickplace.controller import PolicyCore, configure_kinematics, ready_pose  # noqa: E402
from pickplace.env import DEFAULT_MODEL  # noqa: E402
from pickplace.evaluate import load_policy  # noqa: E402
from pickplace.kinematics import GRIPPER_INDEX, JOINT_NAMES, ArmKinematics  # noqa: E402
from pickplace.observation import build_observation  # noqa: E402

OUT = ROOT / "reports/real_inrange"
RUN = "A_front_p25_h1"
LOG = ROOT / "logs/real"


# ----------------------------------------------------------------------------- 공통
def load_stack():
    run_dir = ROOT / "runs" / RUN
    cfg = yaml.safe_load((run_dir / "run_config.yaml").read_text(encoding="utf-8"))
    model = load_policy(run_dir / "policy_final.zip", cfg["training"]["algorithm"])
    c = cfg["control"]
    kin = ArmKinematics(DEFAULT_MODEL, iterations=c["ik_iterations"], damping=c["ik_damping"],
                        orientation_weight=c["ik_orientation_weight"])
    configure_kinematics(cfg, kin)
    return cfg, model, kin


def trial_list():
    """analyze_real_failures_1217 로 범위 안 회차와 첫 닫힘 결과를 얻는다."""
    from tools.analyze_real_failures_1217 import analyze, kin_from_cfg
    kin = kin_from_cfg()
    out = []
    for p in sorted(LOG.glob("20261217_*_trial*.csv")):
        a = analyze(p, kin)
        if a["note"] == "tilt" or not a["obs_in_x"] or not a["closes"]:
            continue
        fc = a["closes"][0]
        out.append({"file": p.name, "path": p, "offset_x": a["offset_x"], "category": a["category"],
                    "first_grasp": bool(fc["grasp"]), "t_close": fc["t"], "dx_mm": fc["dx_mm"], "dy_mm": fc["dy_mm"],
                    "obs0": a["obs0"], "actual": a["actual"]})
    return out


def rows_of(path: Path):
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def fq(r, pfx="q_"):
    return np.array([float(r[pfx + n]) for n in JOINT_NAMES], dtype=float)


def first_close_idx(rows):
    return next(i for i in range(1, len(rows)) if rows[i]["hold_close"] == "1" and rows[i - 1]["hold_close"] != "1")


# ----------------------------------------------------------------------------- 1) 재생 충실도
def cmd_replay(args):
    from real.policy_runner import RealRunnerAdapter, select_runner_cfg
    cfg, model, kin = load_stack()
    rcfg = yaml.safe_load((ROOT / "real/config/real.yaml").read_text(encoding="utf-8"))
    rn = select_runner_cfg(rcfg["runner"], cfg)
    q_ready = ready_pose(cfg, kin)
    res = []
    for tr in trial_list():
        rows = rows_of(tr["path"])
        ic = first_close_idx(rows)
        core = PolicyCore(cfg, kin, model)
        ad = RealRunnerAdapter(core, kin, q_ready, rn)
        ad.reset()
        diffs, rep_close = [], None
        tgt_diff = []
        obs_close = None
        for i, r in enumerate(rows[: ic + 1]):
            vis = r["cube_visible"] == "1"
            cxy = np.array([float(r["cube_x"]), float(r["cube_y"])]) if vis else None
            cyaw = float(r["cube_yaw"]) if vis else None
            q_cmd, q_tgt, act, info, meta = ad.step(float(r["t"]), fq(r), cxy, cyaw)
            la = np.array([float(r[k]) for k in ("a_dx", "a_dy", "a_dz", "a_dyaw", "a_grip")])
            diffs.append(float(np.max(np.abs(np.asarray(act) - la))))
            tgt_diff.append(float(np.max(np.abs(np.asarray(q_tgt)[:5] - fq(r, "tgt_")[:5]))))
            if rep_close is None and bool(meta["hold_close"]):
                rep_close = i
            if i == ic:
                obs_close = np.asarray(info["obs"], dtype=float)
        d = np.array(diffs)
        res.append({"file": tr["file"], "cat": tr["category"], "grasp": tr["first_grasp"], "log_close_i": ic,
                    "rep_close_i": rep_close, "act_diff_max": float(d.max()), "act_diff_med": float(np.median(d)),
                    "tgt_diff_max_rad": float(max(tgt_diff)), "n": len(d),
                    "dx_mm": tr["dx_mm"], "dy_mm": tr["dy_mm"],
                    "obs_close": obs_close.round(5).tolist()})
        print(f"{tr['file']:<32} {'grasp' if tr['first_grasp'] else 'EMPTY':<5} close log={ic} rep={rep_close} "
              f"|Δa| max={d.max():.4f} med={np.median(d):.5f} |Δtgt| max={max(tgt_diff):.4f} rad")
    (OUT / "replay_fidelity.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    ok = sum(r["rep_close_i"] == r["log_close_i"] for r in res)
    print(f"\nclose tick match {ok}/{len(res)}; max |Δa| over all = {max(r['act_diff_max'] for r in res):.4f}")


# ----------------------------------------------------------------------------- 2) 운동학 폐루프 롤아웃
def rollout(core: PolicyCore, kin, q0, cube_xy, cube_yaw, *, q_bias=None, lag=1.0, yaw_override=None,
            max_steps=400, obs_delay=0):
    """서보 = 목표 추종(lag=1 완전, <1 1차 지연). 큐브는 관측 좌표에 정지. 첫 닫힘 명령 틱의 Δ(관측 프레임)와 q 반환.
    q_bias: 정책 관측 q 에만 더하는 고정 편향(실 관절 판독 편향 모사). Δ 는 관측 q 기준(실물 Δ 정의와 같음)과 참 q 기준 둘 다."""
    core.reset()
    q = np.asarray(q0, dtype=float).copy()
    qb = np.zeros(6) if q_bias is None else np.asarray(q_bias, dtype=float)
    yaw = cube_yaw if yaw_override is None else yaw_override
    hist = []
    for k in range(max_steps):
        hist.append(q.copy())
        q_obs = hist[max(0, len(hist) - 1 - obs_delay)] + qb
        q_tgt, act, info = core.step(q_obs, np.asarray(cube_xy, float), yaw)
        if act[4] > 0:
            gp_o = kin.fk(q_obs)["grasp_point"]
            gp_t = kin.fk(q)["grasp_point"]
            return {"k": k, "t": k * core.dt, "dx_mm": (cube_xy[0] - gp_o[0]) * 1e3, "dy_mm": (cube_xy[1] - gp_o[1]) * 1e3,
                    "gpz_mm": gp_o[2] * 1e3, "dx_true_mm": (cube_xy[0] - gp_t[0]) * 1e3,
                    "dy_true_mm": (cube_xy[1] - gp_t[1]) * 1e3, "q": q.round(4).tolist()}
        # commanded 기준: q_tgt 는 직전 목표에서 적분됨. 관측 편향이 있으면 참 관절은 (목표 − 편향) 으로 간다.
        q_goal = np.asarray(q_tgt, float) - qb
        q = q + lag * (q_goal - q)
    return {"k": None, "t": None, "dx_mm": float("nan"), "dy_mm": float("nan"), "gpz_mm": float("nan"),
            "dx_true_mm": float("nan"), "dy_true_mm": float("nan"), "q": q.round(4).tolist()}


def obs0_of(rows):
    r = next(r for r in rows if r["cube_visible"] == "1")
    return np.array([float(r["cube_x"]), float(r["cube_y"])]), float(r["cube_yaw"])


def cmd_sweep(args):
    cfg, model, kin = load_stack()
    trials = trial_list()
    out_rows = []

    def rec(tr, name, val, r):
        out_rows.append({"file": tr["file"], "grasp": int(tr["first_grasp"]), "probe": name, "value": val,
                         **{k: (None if v is None else (round(v, 3) if isinstance(v, float) else v))
                            for k, v in r.items() if k != "q"}})

    for tr in trials:
        rows = rows_of(tr["path"])
        core = PolicyCore(cfg, kin, model)
        q0 = fq(rows[0])
        cxy, cyaw = obs0_of(rows)
        ic = first_close_idx(rows)
        q_close_real = fq(rows[ic])
        base = rollout(core, kin, q0, cxy, cyaw)
        rec(tr, "base", 0, base)
        base_lag = rollout(core, kin, q0, cxy, cyaw, lag=0.5)
        rec(tr, "lag0.5", 0.5, base_lag)
        rec(tr, "lag0.3", 0.3, rollout(core, kin, q0, cxy, cyaw, lag=0.3))
        rec(tr, "obs_delay_q", 2, rollout(core, kin, q0, cxy, cyaw, obs_delay=2))
        # 실제 닫힘 q 와 롤아웃 닫힘 q 차(관절별)
        dq = np.asarray(base["q"]) - q_close_real if base["k"] is not None else np.full(6, np.nan)
        rec(tr, "dq_rollout_minus_real", 0, {f"dq_{n}": float(dq[j]) for j, n in enumerate(JOINT_NAMES)})
        for dy in (-0.010, -0.005, 0.005, 0.010):
            rec(tr, "cube_y", dy * 1e3, rollout(core, kin, q0, cxy + [0, dy], cyaw))
        for dx in (-0.008, 0.008):
            rec(tr, "cube_x", dx * 1e3, rollout(core, kin, q0, cxy + [dx, 0], cyaw))
        for yd in (0.0, 10.0, -10.0, 20.0, -20.0, 45.0):
            rec(tr, "yaw_abs_deg", yd, rollout(core, kin, q0, cxy, cyaw, yaw_override=math.radians(yd)))
        rec(tr, "yaw_flip", 1, rollout(core, kin, q0, cxy, cyaw, yaw_override=-cyaw))
        for j in range(5):
            for b in (-0.04, 0.04):
                qb = np.zeros(6)
                qb[j] = b
                rec(tr, f"qbias_{JOINT_NAMES[j]}", b, rollout(core, kin, q0, cxy, cyaw, q_bias=qb))
        print(f"{tr['file']:<32} {'grasp' if tr['first_grasp'] else 'EMPTY'} real Δ=({tr['dx_mm']:+.1f},{tr['dy_mm']:+.1f}) "
              f"roll Δ=({base['dx_mm']:+.1f},{base['dy_mm']:+.1f}) t={base['t']} lag.5 Δ=({base_lag['dx_mm']:+.1f},{base_lag['dy_mm']:+.1f}) "
              f"t_real={tr['t_close']:.2f} obs=({cxy[0]:.4f},{cxy[1]:+.4f},{math.degrees(cyaw):+.0f}°)")
    keys = sorted({k for r in out_rows for k in r}, key=lambda k: (k not in ("file", "grasp", "probe", "value"), k))
    with (OUT / "sweep_rollout.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(out_rows)
    print(f"saved {OUT / 'sweep_rollout.csv'} ({len(out_rows)} rows)")


# ----------------------------------------------------------------------------- 3) MuJoCo 재현
class CloseProbe:
    """frame_cb: 정책이 처음 닫힘을 명령한 스텝의 '결정에 쓰인 관측'(직전 _obs_cache) 기준 Δ 를 기록."""

    def __init__(self):
        self.prev = None
        self.first = None
        self.lifted_first = None
        self.gpx5 = None

    def __call__(self, env, info):
        if self.first is None and env.grip_closed_cmd and self.prev is not None:
            c = self.prev
            cube_true = env.cube_pos()
            q_true_prev = c["q_true"]
            gp_t = env.kin.fk(q_true_prev)["grasp_point"]
            self.first = {"t": float(env.data.time), "dx_mm": (c["cube_est"][0] - c["grasp_point"][0]) * 1e3,
                          "dy_mm": (c["cube_est"][1] - c["grasp_point"][1]) * 1e3, "gpz_mm": c["grasp_point"][2] * 1e3,
                          "dx_true_mm": (c["cube_true"][0] - gp_t[0]) * 1e3, "dy_true_mm": (c["cube_true"][1] - gp_t[1]) * 1e3,
                          "q_obs": c["q_obs"].round(4).tolist(), "cube_push_mm": float(np.hypot(*(cube_true[:2] - c["cube0"]))) * 1e3}
        if self.first is None and abs(float(env.data.time) - 5.0) < 0.026:
            self.gpx5 = float(env.kin.fk(env.joint_q())["grasp_point"][0])
        oc = env._obs_cache
        self.prev = {"cube_est": np.asarray(oc["cube_est"]).copy(), "grasp_point": np.asarray(oc["grasp_point"]).copy(),
                     "q_obs": np.asarray(oc["q_obs"]).copy(), "q_true": env.joint_q().copy(),
                     "cube_true": env.cube_pos().copy(),
                     "cube0": (self.prev or {}).get("cube0", env.cube_pos()[:2].copy())}


class ClockProxy:
    """진단 전용: 정책 관측 time_fraction(obs[27]) 을 늘린 시계로 바꿔 predict (러너 시계 재매핑 대안의 시뮬 검증용)."""

    def __init__(self, model, stretch: float):
        self.model, self.k = model, float(stretch)

    def predict(self, obs, deterministic=True):
        o = np.array(obs, copy=True)
        o[27] = 1.0 - (1.0 - float(o[27])) / self.k
        return self.model.predict(o, deterministic=deterministic)


class GuardProxy:
    """진단 전용: 아직 닫힘 명령 전(obs[26]==0)이면 관측 Δ(obs[16:18]=큐브−그립점)가 창 밖일 때 닫기를 막는다(a_grip=-1).
    창 = docs/42 §4-3 성공 창 Δx −2~+22 mm, |Δy| ≤ 9 mm (러너 파지 가드 대안의 시뮬 검증용)."""

    def __init__(self, model, dx=(-0.002, 0.022), dy=0.009):
        self.model, self.dx, self.dy = model, dx, dy

    def predict(self, obs, deterministic=True):
        a, st = self.model.predict(obs, deterministic=deterministic)
        if a[4] > 0 and obs[26] < 0.5:
            rx, ry = float(obs[16]), float(obs[17])
            if not (self.dx[0] <= rx <= self.dx[1] and abs(ry) <= self.dy):
                a = np.array(a, copy=True)
                a[4] = -1.0
        return a, st


class ClockHoldProxy:
    """진단 전용: 파지 전(잡힘·닫힘 명령 없음)이고 관측 Δ 가 창 밖이면 정책 시계 time_fraction 을 gate 아래로 내려가지 않게 붙잡는다.
    붙잡은 만큼 오프셋으로 누적해 이후(창 안·닫힘·운반)는 그 지점부터 정상 속도로 흐른다. 실제 시간 tf_raw < floor 이면 붙잡지 않는다."""

    def __init__(self, model, gate=0.83, floor=0.5, dx=(-0.002, 0.022), dy=0.009):
        self.model, self.gate, self.floor, self.dx, self.dy = model, gate, floor, dx, dy
        self.off = 0.0

    def predict(self, obs, deterministic=True):
        o = np.array(obs, copy=True)
        if o[27] >= 0.999:
            self.off = 0.0
        tf = float(o[27]) + self.off
        pre = o[25] < 0.5 and o[26] < 0.5
        inwin = self.dx[0] <= float(o[16]) <= self.dx[1] and abs(float(o[17])) <= self.dy
        if pre and not inwin and tf < self.gate and float(o[27]) > self.floor:
            self.off += self.gate - tf
            tf = self.gate
        o[27] = min(tf, 1.0)
        return self.model.predict(o, deterministic=deterministic)


def _sim_worker(job):
    from tools.eval_grid import FlagRecorder, GridEnv
    from pickplace.evaluate import run_episode
    cfg, model, _ = load_stack()
    for ep in job.get("env_exp") or []:
        from pickplace.env import deep_update
        cfg = deep_update(cfg, yaml.safe_load(Path(ep).read_text(encoding="utf-8")) or {})
    env = GridEnv(config=cfg, obs_bias_xy=job["bias"], obs_bias_mode="replace")
    if job.get("servo_strength") is not None:
        env.set_servo_strength(job["servo_strength"])
    if float(job.get("time_stretch", 1.0)) != 1.0:
        model = ClockProxy(model, job["time_stretch"])
    if job.get("clock_hold"):
        model = ClockHoldProxy(model)
    if job.get("grasp_guard"):
        model = GuardProxy(model)
    out = []
    try:
        for (name, x, y, yaw_deg) in job["poses"]:
            for s in job["seeds"]:
                env.set_start(x, y, math.radians(yaw_deg))
                probe, flags = CloseProbe(), FlagRecorder()

                def cb(e, i):
                    probe(e, i)
                    flags(e, i)
                row = run_episode(model, env, s, frame_cb=cb)
                fl = flags.flags(env, row)
                fc = probe.first or {}
                out.append({"file": name, "x": x, "y": y, "yaw_deg": yaw_deg, "bias_x": job["bias"][0], "seed": s,
                            "success": int(row["success"]), "end_reason": row["end_reason"],
                            "closed": int(fl["closed"]), "lifted": int(fl["lifted"]), "empty_close": int(fl["empty_close"]),
                            "jb": np.round(env._dr["joint_obs_bias"], 4).tolist(), "gpx5": probe.gpx5,
                            **{k: (round(v, 2) if isinstance(v, float) else v) for k, v in fc.items()}})
    finally:
        env.close()
    return out


def cmd_sim(args):
    trials = trial_list()
    poses = [(tr["file"], round(tr["actual"][0], 4), round(tr["actual"][1], 4), round(tr["actual"][2], 1)) for tr in trials]
    meta = {tr["file"]: tr for tr in trials}
    jobs = []
    biases = [[b, 0.0] for b in args.biases]
    for bias in biases:
        for chunk in np.array_split(np.arange(len(poses)), max(1, args.jobs // len(biases))):
            jobs.append({"bias": bias, "poses": [poses[i] for i in chunk], "seeds": args.seeds, "env_exp": args.env_exp,
                         "servo_strength": args.servo_strength, "time_stretch": args.time_stretch,
                         "grasp_guard": args.grasp_guard, "clock_hold": args.clock_hold})
    if args.jobs > 1:
        import multiprocessing as mp
        with mp.get_context("spawn").Pool(args.jobs) as pool:
            res = pool.map(_sim_worker, jobs)
    else:
        res = [_sim_worker(j) for j in jobs]
    rows = [r for rr in res for r in rr]
    for r in rows:
        r["real_grasp"] = int(meta[r["file"]]["first_grasp"])
        r["real_offset_x"] = meta[r["file"]]["offset_x"]
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with (OUT / f"sim_repro{args.tag}.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"saved {OUT / f'sim_repro{args.tag}.csv'} ({len(rows)} rows)")


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("replay")
    sp.add_parser("sweep")
    s = sp.add_parser("sim")
    s.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    s.add_argument("--jobs", type=int, default=2)
    s.add_argument("--env-exp", nargs="*", default=[], help="평가 환경 오버레이(yaml)")
    s.add_argument("--tag", default="", help="출력 파일 접미사 (sim_repro<tag>.csv)")
    s.add_argument("--biases", nargs="+", type=float, default=[0.0, 0.008], help="고정 관측 x 편향 목록 [m]")
    s.add_argument("--servo-strength", type=float, default=None, help="env.set_servo_strength (real_fit 오버레이와 함께)")
    s.add_argument("--grasp-guard", action="store_true", help="진단용 파지 창 가드 래퍼")
    s.add_argument("--clock-hold", action="store_true", help="진단용 접근 단계 시계 붙잡기 래퍼")
    s.add_argument("--time-stretch", type=float, default=1.0, help="진단용 정책 시계 늘리기 배율 k (obs[27]=1-(1-tf)/k)")
    a = ap.parse_args()
    {"replay": cmd_replay, "sweep": cmd_sweep, "sim": cmd_sim}[a.cmd](a)


if __name__ == "__main__":
    main()
