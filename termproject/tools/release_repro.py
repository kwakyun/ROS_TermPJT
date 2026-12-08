"""[진단] 문제 4 — 목표 위에서 잡은 채 놓지 않음(timeout_carrying) 원인 규명 + 외부 놓기 보조 규칙 시험.

정책·환경 코드는 수정하지 않는다. 모든 변형은 바깥 래퍼(행동 덮어쓰기, 관측 재구성, env 하위 클래스)로만 만든다.

단계 (--steps 로 골라 실행, 기본 전부)
  trace : seed 9, 1034 스텝별 기록(추정/참값 margin, 손 안 yaw, obs[16:19]·[28]·[29]·margin 특징, a, gp) + 타임라인 그림
  cf    : 반사실  (a) margin 특징만 바꿔 a_grip 이 열림(≤0)으로 바뀌는 조건   (b) 손 안 yaw=0 가정 관측
                  (c) UniformScaleEnv (4관절 같은 비율 축소)        + 성공 에피소드의 '놓기 시작 순간' 추정 margin 분포
  stats : 110회(공식 10 + 추가 100) 전체 — 목표 반경 35 mm 안에서 잡은 채 1 s 이상 머문 구간, 손 안 yaw 분포(성공/실패)
  grid  : 놓기 보조 규칙 (m, h, T) 격자 × {per_joint, uniform} → 성공률·timeout_carrying·outside_goal·낙하

결정성: DR off, 정책 deterministic → 같은 seed 는 같은 궤적. 그래서 규칙이 '기준 궤적에서 한 번도 발동하지 않는' 에피소드는
기준 결과를 그대로 쓰고, 발동하는 에피소드만 다시 시뮬레이션한다(결과 동일, 시간 절약).

실행: python -m tools.release_repro            (전체, 약 15~25분, 프로세스 3개)
      python -m tools.release_repro --quick    (공식 10 + 추가 10, 작은 격자)
산출물: reports/release/
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import pickle
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import yaml

from pickplace.env import ROOT, PickPlaceEnv
from pickplace.geometry import fold_quarter
from pickplace.kinematics import GRIPPER_INDEX, JOINT_NAMES, ROLL_INDEX
from pickplace.observation import build_observation, est_goal_margin

try:  # 단일 출처: 떨림 진단 도구의 같은 계산을 재사용
    from tools.jitter_counterfactual import UniformScaleEnv
except Exception:  # pragma: no cover - 도구가 바뀌어도 이 진단은 돌아가게
    class UniformScaleEnv(PickPlaceEnv):
        def action_to_joint_target(self, action, q_meas):
            cmd = getattr(self, "cmd", None)
            q_t, err = self.mapper(action, q_meas)
            if cmd is not None:
                lim = self.vmax[:4] * self.dt
                d = q_t[:4] - cmd[:4]
                s = float(np.max(np.abs(d) / lim))
                if s > 1.0:
                    q_t = q_t.copy(); q_t[:4] = cmd[:4] + d / s
            return q_t, err

OUT = ROOT / "reports" / "release"
CACHE = ROOT.parent / "agent" / "plan24" / "cache_w3"   # 큰 궤적 캐시(.pkl)는 git 비추적 폴더에 둔다
GOAL_R = 0.035          # 실물 open_hold_goal_r_m 과 같은 반경
DWELL_S = 1.0


# ===================================================================== env 변형
class CloseHoldMixin:
    """실물 policy_runner 의 close_hold 흉내: 닫힘 명령 시작 시점의 팔 관절(5)을 고정,
    q_thr: 실물 0.16 = 실물 파지 q(0.172) − 0.012 → 시뮬 파지 q 중앙값(0.051) − 0.012 ≈ 0.04 로 환산.
    q_gripper ≤ q_thr, 경과 ≥ max_s, 또는 (경과 ≥ 0.30 s 이고 그리퍼 정지 ≥ stall_s) 이면 해제."""
    close_hold_cfg = dict(q_thr=0.04, max_s=1.3, stall_s=0.25, open_thresh=0.0)

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        raw = self.mapper
        self.mapper = lambda action, q: self._close_hold(*raw(action, q), action, q)

    def reset(self, *a, **k):
        self._ch = dict(t0=None, arm=None, last_g=None, stall=0.0, done=False)
        self.close_hold_steps = 0
        return super().reset(*a, **k)

    def _close_hold(self, q_t, err, action, q_meas):
        c, s = self.close_hold_cfg, self._ch
        t, g = float(self.data.time), float(q_meas[GRIPPER_INDEX])
        reset = (action[4] <= c["open_thresh"]) if s["t0"] is not None else (action[4] <= 0.0)
        if reset:
            s.update(t0=None, arm=None, last_g=None, stall=0.0, done=False)
            return q_t, err
        if s["t0"] is None:
            s.update(t0=t, arm=np.asarray(q_meas[:5], float).copy(), last_g=g, stall=0.0, done=False)
        elif abs(g - s["last_g"]) < 0.008:
            s["stall"] += self.dt
        else:
            s["stall"], s["last_g"] = 0.0, g
        el = t - s["t0"]
        if g <= c["q_thr"] or el >= c["max_s"] or (el >= 0.30 and s["stall"] >= c["stall_s"]):
            s["done"] = True
        if not s["done"]:
            q_t = q_t.copy(); q_t[:5] = s["arm"]
            self.close_hold_steps += 1
        return q_t, err


class RollPlusMixin:
    """[진단 전용 반사실] 손목 roll 관절 상한을 +extra rad 넓힌다(모델 jnt_range·actuator ctrlrange·IK 범위).
    실물에는 없는 조건 — 'roll 상한이 맴돎의 원인인가' 만 확인한다."""
    roll_extra = 0.8

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        import mujoco
        jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, JOINT_NAMES[ROLL_INDEX])
        self.model.jnt_range[jid, 1] += self.roll_extra
        aid = self.act[ROLL_INDEX]
        if self.model.actuator_ctrllimited[aid]:
            self.model.actuator_ctrlrange[aid, 1] += self.roll_extra
        self.kin.ranges[ROLL_INDEX, 1] += self.roll_extra


class CloseHoldEnv(CloseHoldMixin, PickPlaceEnv):
    pass


class RollPlusEnv(RollPlusMixin, PickPlaceEnv):
    pass


class CloseHoldUniformEnv(CloseHoldMixin, UniformScaleEnv):
    pass


ENV_CLASSES = {("per_joint", False): PickPlaceEnv, ("uniform", False): UniformScaleEnv,
               ("per_joint", True): CloseHoldEnv, ("uniform", True): CloseHoldUniformEnv,
               ("roll_plus", False): RollPlusEnv}


# ===================================================================== 외부 래퍼
class ReleaseRule:
    """놓기 보조 규칙(외부 래퍼, 관측 가능한 양만 사용 — 실물에 그대로 옮길 수 있음).
    기본(descend=False): 잡힘(그리퍼 각도 기반 추정) ∧ 추정 margin ≥ m ∧ gp_z ≤ h ∧ |v_gp| ≤ v 가 T 초 지속 →
      a_grip = -1, 팔 정지(a[:4]=0) 래치. q_grip ≥ 0.40 또는 0.85 s 후 0.15 s 안정화하고 해제(실물 release_latch 와 같은 숫자).
    descend=True (내려놓기 보조): 잡힘 ∧ 추정 margin ≥ m ∧ 추정 큐브-목표 수평거리 ≤ 35 mm ∧ |v_gp| ≤ v 가 T 초 지속 →
      xy·roll 정지, a_dz=-1 로 gp_z ≤ h(또는 2 s)까지 내린 뒤 위와 같은 열림 래치."""

    def __init__(self, m: float, h: float, T: float, v: float = 0.010, open_q: float = 0.40,
                 max_s: float = 0.85, settle_s: float = 0.15, freeze_arm: bool = True,
                 descend: bool = False, descend_max_s: float = 2.0):
        self.m, self.h, self.T, self.v = m, h, T, v
        self.open_q, self.max_s, self.settle_s, self.freeze = open_q, max_s, settle_s, freeze_arm
        self.descend, self.descend_max_s = descend, descend_max_s
        self.reset()

    def reset(self):
        self.acc = 0.0; self.phase = None; self.t0 = None; self.done_t = None
        self.prev_gp = None; self.fired = []

    @property
    def latched(self):
        return self.phase is not None

    def condition(self, env, obs) -> bool:
        gp = np.asarray(obs[6:9], float)
        sp = 0.0 if self.prev_gp is None else float(np.linalg.norm(gp - self.prev_gp)) / env.dt
        self.prev_gp = gp
        est_m = float(obs[-2]) * env.goal_half
        base = bool(obs[25] > 0.5) and est_m >= self.m and sp <= self.v
        if self.descend:
            return base and float(np.linalg.norm(obs[19:21])) <= GOAL_R
        return base and gp[2] <= self.h

    def __call__(self, env, obs, a):
        t = float(env.data.time)
        ok = self.condition(env, obs)
        if self.phase is None:
            self.acc = self.acc + env.dt if ok else 0.0
            if self.acc + 1e-9 >= self.T:
                self.phase = "descend" if self.descend else "open"
                self.t0, self.done_t, self.acc = t, None, 0.0
                self.fired.append(round(t, 2))
        if self.phase == "descend":
            if float(obs[8]) <= self.h or t - self.t0 + 1e-9 >= self.descend_max_s:
                self.phase, self.t0 = "open", t
            else:
                a = a.copy(); a[:2] = 0.0; a[3] = 0.0; a[2] = -1.0; a[4] = 1.0
                return a
        if self.phase == "open":
            g = float(env.joint_q()[GRIPPER_INDEX])
            if self.done_t is None and (g >= self.open_q or t - self.t0 + 1e-9 >= self.max_s):
                self.done_t = t
            if self.done_t is not None and t - self.done_t + 1e-9 >= self.settle_s:
                self.phase = None
            else:
                a = a.copy(); a[4] = -1.0
                if self.freeze:
                    a[:4] = 0.0
        return a


def yaw0_obs(env, obs, min_gp_z: float = -1.0):
    """손 안 yaw = 0 (목표 축 정렬) 가정 관측: 잡힘일 때(그리고 gp_z > min_gp_z 일 때)만 큐브 추정 yaw 를 0 으로 바꿔 관측을 다시 만든다."""
    c = env._obs_cache
    if not c["grasped_est"] or float(c["grasp_point"][2]) <= min_gp_z:
        return obs
    q = env.joint_q()
    return build_observation(
        variant=env.obs_variant, joint_q=q, grasp_point=c["grasp_point"], gripper_yaw=c["gripper_yaw"],
        cube_xyz=c["cube_est"], cube_yaw=0.0, goal_xyz=env.goal_xyz, grasped=True,
        gripper_cmd_closed=env.grip_closed_cmd, cube_visible=c["meas_xy"] is not None,
        time_fraction=float(obs[27]), include_goal_margin=env.include_goal_margin,
        cube_half=env.half, goal_half=env.goal_half)


# ===================================================================== 실행 코어
_G: dict = {}


def load_run(run: str, which: str):
    from pickplace.evaluate import load_policy
    rd = ROOT / "runs" / run
    cfg = yaml.safe_load((rd / "run_config.yaml").read_text(encoding="utf-8"))
    return cfg, load_policy(rd / f"policy_{which}.zip", cfg["training"]["algorithm"])


def _init(run, which):
    import torch
    torch.set_num_threads(1)
    _G["cfg"], _G["model"] = load_run(run, which)
    _G["envs"] = {}


def _env(mode: str, close_hold: bool):
    key = (mode, close_hold)
    if key not in _G["envs"]:
        _G["envs"][key] = ENV_CLASSES[key](config=_G["cfg"])
    return _G["envs"][key]


def episode_seeds(cfg, quick: bool) -> list[int]:
    ev = cfg["evaluation"]
    n = 10 if quick else ev["extra_episodes"]
    return list(ev["official_seeds"]) + [ev["extra_seed_start"] + i for i in range(n)]


def run_episode(model, env, seed, rule: ReleaseRule | None = None, obs_fn=None, record=True):
    obs, info = env.reset(seed=seed)
    if rule is not None:
        rule.reset()
    rows, done = [], False
    while not done:
        po = obs_fn(env, obs) if obs_fn else obs
        a, _ = model.predict(po, deterministic=True)
        a_pol = np.asarray(a, float).copy()
        a = rule(env, obs, a_pol) if rule is not None else a_pol
        obs, _, term, trunc, info = env.step(a)
        done = term or trunc
        if record:
            q = env.joint_q(); f = env.kin.fk(q); c = env.cube_pos(); con = env._contacts(); oc = env._obs_cache
            rows.append(dict(
                t=round(float(env.data.time), 3), stage=int(info["stage"]),
                a_dx=a_pol[0], a_dy=a_pol[1], a_dz=a_pol[2], a_dyaw=a_pol[3], a_grip=a_pol[4], a_grip_applied=float(a[4]),
                gp_x=f["grasp_point"][0], gp_y=f["grasp_point"][1], gp_z=f["grasp_point"][2],
                grip_yaw=float(f["gripper_yaw"]), grip_q=float(q[GRIPPER_INDEX]),
                q_roll=float(q[ROLL_INDEX]), roll_hi=float(env.kin.ranges[ROLL_INDEX, 1]), roll_lo=float(env.kin.ranges[ROLL_INDEX, 0]),
                cube_x=c[0], cube_y=c[1], cube_z=c[2], cube_yaw=float(env.cube_yaw()),
                yaw_goal_deg=float(np.degrees(fold_quarter(env.cube_yaw()))),
                yaw_hand_deg=float(np.degrees(fold_quarter(env.cube_yaw() - f["gripper_yaw"]))),
                margin_true_mm=info["goal_margin_m"] * 1000,
                margin_est_mm=float(obs[-2]) * env.goal_half * 1000, est_inside=float(obs[-1]),
                est_x=float(oc["cube_est"][0]), est_y=float(oc["cube_est"][1]),
                yaw_est_deg=float(np.degrees(fold_quarter(oc["cube_yaw_est"]))),
                o16=float(obs[16]), o17=float(obs[17]), o18=float(obs[18]), o28=float(obs[28]), o29=float(obs[29]),
                grasped_est=int(oc["grasped_est"]), both=int(con["fixed"] and con["moving"]),
                floor=int(con["floor"]), robot=int(con["robot"]),
                d_goal_mm=float(np.linalg.norm(c[:2] - env.goal_xy)) * 1000,
            ))
    summ = dict(seed=seed, start_x=info["start_xy"][0], start_y=info["start_xy"][1],
                start_yaw_deg=float(np.degrees(info["start_yaw"])),
                start_yaw_fold_deg=float(np.degrees(fold_quarter(info["start_yaw"]))),
                success=bool(info["is_success"]), end_reason=info["end_reason"], drops=int(info["drops"]),
                sim_time_s=round(float(info["sim_time"]), 2), final_margin_mm=round(info["goal_margin_m"] * 1000, 2),
                events=";".join(f"{t}:{n}" for t, n in env.tracker.events),
                rule_fired=";".join(map(str, rule.fired)) if rule is not None else "",
                close_hold_steps=int(getattr(env, "close_hold_steps", 0)))
    return summ, rows


def _job(args):
    seed, mode, close_hold, rule_p, obs_mode, record = args
    rule = ReleaseRule(**rule_p) if rule_p else None
    obs_fn = {"yaw0": yaw0_obs, "yaw0_air": lambda e, o: yaw0_obs(e, o, 0.025)}.get(obs_mode)
    return run_episode(_G["model"], _env(mode, close_hold), seed, rule, obs_fn, record)


def run_many(pool, seeds, mode="per_joint", close_hold=False, rule_p=None, obs_mode=None, record=True):
    return pool.map(_job, [(s, mode, close_hold, rule_p, obs_mode, record) for s in seeds], chunksize=1)


def baseline_traces(pool, seeds, mode, close_hold=False, tag=None, refresh=False):
    """기준 궤적(스텝 기록 포함)을 캐시한다 — drag_analysis 도 같은 캐시를 쓴다."""
    tag = tag or f"{mode}{'_closehold' if close_hold else ''}"
    p = CACHE / f"traces_{tag}.pkl"
    if p.exists() and not refresh:
        d = pickle.loads(p.read_bytes())
        if all(s in d for s in seeds):
            return {s: d[s] for s in seeds}
    res = run_many(pool, seeds, mode, close_hold)
    d = {r[0]["seed"]: r for r in res}
    if p.exists():
        old = pickle.loads(p.read_bytes()); old.update(d); d = old
    CACHE.mkdir(parents=True, exist_ok=True)
    p.write_bytes(pickle.dumps(d))
    return {s: d[s] for s in seeds}


# ===================================================================== 분석 함수
def segments(mask: np.ndarray):
    """True 연속 구간 [(i0, i1_exclusive)]."""
    out, i, n = [], 0, len(mask)
    while i < n:
        if mask[i]:
            j = i
            while j < n and mask[j]:
                j += 1
            out.append((i, j)); i = j
        else:
            i += 1
    return out


def col(rows, k):
    return np.array([r[k] for r in rows], float)


def dwell_stats(rows, dt):
    """목표 반경 GOAL_R 안에서 잡은 채(양 손가락 접촉) 머문 구간."""
    if not rows:
        return dict(n_dwell=0, max_dwell_s=0.0, tot_dwell_s=0.0)
    m = (col(rows, "both") > 0) & (col(rows, "d_goal_mm") <= GOAL_R * 1000)
    seg = [(a, b) for a, b in segments(m) if (b - a) * dt + 1e-9 >= DWELL_S]
    durs = [(b - a) * dt for a, b in seg]
    return dict(n_dwell=len(seg), max_dwell_s=max(durs) if durs else 0.0, tot_dwell_s=sum(durs))


def release_onset(rows):
    """'놓기 시작': 처음으로 정책 a_grip ≤ 0 이 된 스텝 중, 직전이 잡힘(grasped_est)이고 목표 반경 안인 첫 스텝."""
    for i in range(1, len(rows)):
        r, p = rows[i], rows[i - 1]
        if p["grasped_est"] and r["a_grip"] <= 0 and r["d_goal_mm"] <= GOAL_R * 1000 and p["a_grip"] > 0:
            return i
    return None


def carry_yaw(rows):
    """손 안 yaw(목표축 기준, 접은 값) — 놓기 시작 순간(성공) 또는 잡은 채 목표 반경 안 마지막 값(실패)."""
    i = release_onset(rows)
    if i is not None:
        return rows[i - 1]["yaw_goal_deg"], rows[i - 1]["yaw_hand_deg"], rows[i - 1]["margin_est_mm"], rows[i - 1]["margin_true_mm"]
    held = [r for r in rows if r["both"] and r["d_goal_mm"] <= GOAL_R * 1000]
    if held:
        r = held[-1]
        return r["yaw_goal_deg"], r["yaw_hand_deg"], r["margin_est_mm"], r["margin_true_mm"]
    return (np.nan,) * 4


def write_csv(path: Path, rows: list[dict]):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()})


def hover_steps(rows):
    """맴돎 구간: 잡힘 추정 + 목표 반경 안 + 들린 상태(stage 2) + 정책이 닫힘 유지."""
    return [i for i, r in enumerate(rows) if r["grasped_est"] and r["stage"] == 2
            and r["d_goal_mm"] <= GOAL_R * 1000 and r["a_grip"] > 0]


# ===================================================================== 단계: trace / cf
def replay_obs(env, model, seed, upto_rows):
    """기준 궤적을 재생하며 각 스텝 정책 입력 obs 와 env 캐시를 모은다(정책 질의 반사실용)."""
    obs, _ = env.reset(seed=seed); out = []
    for _ in range(len(upto_rows)):
        out.append((obs.copy(), dict(env._obs_cache), env.joint_q(), float(obs[27])))
        a, _ = model.predict(obs, deterministic=True)
        obs, _, term, trunc, _ = env.step(a)
        if term or trunc:
            break
    return out


def plot_timeline(rows, seed, path, title_extra=""):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t = col(rows, "t")
    fig, ax = plt.subplots(5, 1, figsize=(11, 11), sharex=True)
    ax[0].plot(t, col(rows, "margin_true_mm"), label="margin true"); ax[0].plot(t, col(rows, "margin_est_mm"), label="margin est (obs)")
    ax[0].axhline(0, c="k", lw=.6); ax[0].axhline(1, c="r", lw=.6, ls="--", label="est_inside 1 mm")
    ax[0].set_ylim(-30, 15); ax[0].set_ylabel("mm"); ax[0].legend(fontsize=8, loc="lower right")
    ax[1].plot(t, col(rows, "yaw_goal_deg"), label="cube yaw vs goal (fold)"); ax[1].plot(t, col(rows, "yaw_hand_deg"), label="cube yaw vs gripper (fold)")
    ax[1].plot(t, col(rows, "yaw_est_deg"), ls=":", label="est yaw (fold)"); ax[1].set_ylabel("deg"); ax[1].legend(fontsize=8)
    ax[2].plot(t, col(rows, "a_grip"), label="a_grip"); ax[2].plot(t, col(rows, "a_dx"), label="a_dx"); ax[2].plot(t, col(rows, "a_dy"), label="a_dy")
    ax[2].plot(t, col(rows, "a_dz"), label="a_dz", alpha=.6); ax[2].axhline(0, c="k", lw=.6); ax[2].legend(fontsize=8, ncol=4)
    ax[3].plot(t, (col(rows, "est_x") - 0.39) * 1000, label="est cube x − goal"); ax[3].plot(t, col(rows, "est_y") * 1000, label="est cube y − goal")
    ax[3].plot(t, (col(rows, "cube_x") - 0.39) * 1000, ls=":", label="true x − goal"); ax[3].plot(t, col(rows, "cube_y") * 1000, ls=":", label="true y − goal")
    ax[3].set_ylim(-40, 40); ax[3].set_ylabel("mm"); ax[3].legend(fontsize=8, ncol=2)
    ax[4].plot(t, col(rows, "gp_z") * 1000, label="gp_z"); ax[4].plot(t, col(rows, "cube_z") * 1000, label="cube_z")
    ax[4].step(t, col(rows, "stage") * 10, label="stage×10", where="post"); ax[4].set_ylabel("mm"); ax[4].legend(fontsize=8)
    ax[4].set_xlabel("t [s]"); fig.suptitle(f"seed {seed} — A_sym_horiz_p90 final {title_extra}")
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


def step_trace_cf(pool, cfg, model, seeds, base_pj, base_uni, md: list):
    env = PickPlaceEnv(config=cfg)
    gh = env.goal_half
    md.append("## 1. seed 9 / 1034 재현과 반사실\n")
    cf_rows = []
    for seed in seeds:
        summ, rows = base_pj[seed]
        write_csv(OUT / f"trace_seed{seed}_per_joint.csv", rows)
        plot_timeline(rows, seed, OUT / f"timeline_seed{seed}.png", f"(per_joint) → {summ['end_reason']}")
        hs = hover_steps(rows)
        H = [rows[i] for i in hs]
        md.append(f"### seed {seed} — {summ['end_reason']}  (시작 yaw {summ['start_yaw_deg']:+.1f}°, 접음 {summ['start_yaw_fold_deg']:+.1f}°)  events `{summ['events']}`\n")
        if H:
            g = lambda k: col(H, k)  # noqa: E731
            md.append(f"- 맴돎 스텝 {len(H)} ({len(H) * env.dt:.1f} s): 참 margin {g('margin_true_mm').mean():+.2f} mm "
                      f"(범위 {g('margin_true_mm').min():+.2f}~{g('margin_true_mm').max():+.2f}), 추정 margin {g('margin_est_mm').mean():+.2f} mm "
                      f"(최대 {g('margin_est_mm').max():+.2f}), est_inside=1 비율 {g('est_inside').mean() * 100:.0f}%")
            md.append(f"- 손 안 yaw: 목표축 기준 {g('yaw_goal_deg').mean():+.1f}° (추정 {g('yaw_est_deg').mean():+.1f}°), 그리퍼 기준 {g('yaw_hand_deg').mean():+.1f}°, obs[29] {g('o29').mean():+.3f}")
            md.append(f"- 추정−참 큐브 위치 오차: x {np.mean(g('est_x') - g('cube_x')) * 1000:+.2f} mm, y {np.mean(g('est_y') - g('cube_y')) * 1000:+.2f} mm")
            md.append(f"- 큐브 중심−목표: x {np.mean(g('cube_x') - 0.39) * 1000:+.2f} ± {np.std(g('cube_x')) * 1000:.2f} mm, y {np.mean(g('cube_y')) * 1000:+.2f} ± {np.std(g('cube_y')) * 1000:.2f} mm")
            md.append(f"- 정책 행동: a_grip {g('a_grip').mean():+.3f} (최소 {g('a_grip').min():+.3f}), a_dx {g('a_dx').mean():+.3f}±{g('a_dx').std():.3f}, "
                      f"a_dy {g('a_dy').mean():+.3f}±{g('a_dy').std():.3f}, a_dz {g('a_dz').mean():+.3f}, a_dyaw {g('a_dyaw').mean():+.3f}")
            md.append(f"- gp_z {g('gp_z').mean() * 1000:.1f} mm, cube_z {g('cube_z').mean() * 1000:.1f} mm, obs[16:19] = ({g('o16').mean() * 1000:+.1f}, {g('o17').mean() * 1000:+.1f}, {g('o18').mean() * 1000:+.1f}) mm")
            # roll 여유: 그리퍼 yaw 변화 = roll 변화(같은 부호, trace 로 확인) → 정렬에 필요한 roll 변화 = -손 안 yaw(목표축)
            lift_i = next((i for i, r in enumerate(rows) if r["stage"] >= 2), hs[0])
            need = -np.radians(rows[lift_i]["yaw_goal_deg"]); q0 = rows[lift_i]["q_roll"]
            avail = (rows[lift_i]["roll_hi"] - q0) if need > 0 else (rows[lift_i]["roll_lo"] - q0)
            at_lim = np.mean((g("q_roll") >= g("roll_hi") - 0.01) | (g("q_roll") <= g("roll_lo") + 0.01))
            t_lim = next((r["t"] for r in H if r["q_roll"] >= r["roll_hi"] - 0.01 or r["q_roll"] <= r["roll_lo"] + 0.01), None)
            md.append(f"- **손목 roll**: 들어올림 순간 q_roll {q0:+.3f} rad, 손 안 yaw {rows[lift_i]['yaw_goal_deg']:+.1f}° → 정렬에 필요한 roll 변화 {need:+.3f} rad, "
                      f"관절 한계까지 여유 {avail:+.3f} rad;  맴돎 중 한계({g('roll_hi')[0]:+.3f}) 접촉 비율 {at_lim * 100:.0f}% (처음 t={t_lim} s);  "
                      f"맴돎 동안 그리퍼 yaw 변화 {np.degrees(np.ptp(g('grip_yaw'))):.1f}° 대비 큐브 yaw 변화 {np.ptp(g('yaw_goal_deg')):.1f}° (손 안 미끄러짐)")
            # 반사실 정책 질의(오프라인): 맴돎 상태의 관측 일부만 바꿔 정책 출력 평균을 본다
            rep = replay_obs(env, model, seed, rows)
            Hobs = [rep[i] for i in hs if i < len(rep)]

            def rebuild(c, q, tf, yaw=None, xy=None):
                cx = np.array(c["cube_est"], float).copy()
                if xy is not None:
                    cx[:2] = xy
                return build_observation(variant=env.obs_variant, joint_q=q, grasp_point=c["grasp_point"], gripper_yaw=c["gripper_yaw"],
                                         cube_xyz=cx, cube_yaw=c["cube_yaw_est"] if yaw is None else yaw, goal_xyz=env.goal_xyz,
                                         grasped=True, gripper_cmd_closed=True, cube_visible=c["meas_xy"] is not None, time_fraction=tf,
                                         include_goal_margin=True, cube_half=env.half, goal_half=gh)

            def query(fn):
                A = np.array([model.predict(fn(o, c, q, tf), deterministic=True)[0] for o, c, q, tf in Hobs], float)
                return A.mean(0), float(np.mean(A[:, 4] <= 0)), float(np.mean(A[:, 2] < 0))

            def setm(o, mm):
                o2 = o.copy(); o2[-2] = np.clip(mm / 1000 / gh, -2, 1); o2[-1] = float(mm >= 1.0); return o2

            variants = [("원래 관측", lambda o, c, q, tf: o)]
            variants += [(f"(a) margin 특징만 {mm:+d} mm", (lambda mm: lambda o, c, q, tf: setm(o, mm))(mm)) for mm in (-8, 0, 4, 8, 12)]
            variants += [("(a') est_inside 만 1", lambda o, c, q, tf: np.r_[o[:-1], 1.0].astype(np.float32)),
                         ("(b) 손 안 yaw=0 (yaw·margin 특징 재계산)", lambda o, c, q, tf: rebuild(c, q, tf, yaw=0.0)),
                         ("(e) 큐브가 목표 중심(xy)에 있다고 가정, yaw 그대로", lambda o, c, q, tf: rebuild(c, q, tf, xy=env.goal_xy)),
                         ("(b)+(e) 목표 중심 + yaw=0", lambda o, c, q, tf: rebuild(c, q, tf, yaw=0.0, xy=env.goal_xy))]
            md.append("\n| 정책 질의(맴돎 스텝 평균) | a_dx | a_dy | a_dz | a_dyaw | a_grip | 열림(a_grip≤0) 비율 | 하강(a_dz<0) 비율 |\n|---|---|---|---|---|---|---|---|")
            res_v = {}
            for name, fn in variants:
                mean, fo, fd = query(fn); res_v[name] = (mean, fo, fd)
                md.append(f"| {name} | {mean[0]:+.3f} | {mean[1]:+.3f} | {mean[2]:+.3f} | {mean[3]:+.3f} | {mean[4]:+.3f} | {fo * 100:.0f}% | {fd * 100:.0f}% |")
            md.append("")
            cf_rows.append(dict(seed=seed, hover_s=len(H) * env.dt, margin_true=g('margin_true_mm').mean(), margin_est=g('margin_est_mm').mean(),
                                yaw_goal=g('yaw_goal_deg').mean(), roll_need=need, roll_avail=avail, roll_at_limit_frac=at_lim,
                                **{f"{k}|{j}": float(v[0][i]) for k, v in res_v.items() for i, j in ((0, "a_dx"), (2, "a_dz"), (4, "a_grip"))}))
        else:
            md.append("- 맴돎 스텝 없음")
        md.append("")
    return cf_rows


def closed_loop_cf(pool, seeds, md):
    md.append("### 폐루프 반사실 (seed 9, 1034)\n")
    md.append("| 변형 | seed | 결과 | 종료 t[s] | 최종 참 margin [mm] | events |\n|---|---|---|---|---|---|")
    out = []
    for name, mode, obs_mode in (("per_joint 기준", "per_joint", None), ("(b) yaw0 관측(잡힘 전체)", "per_joint", "yaw0"),
                                 ("(b') yaw0 관측(gp_z>25mm 공중만)", "per_joint", "yaw0_air"),
                                 ("(c) uniform", "uniform", None), ("(b)+(c)", "uniform", "yaw0"),
                                 ("(d) roll 상한 +0.8 rad [진단]", "roll_plus", None)):
        res = run_many(pool, seeds, mode, False, None, obs_mode, record=False)
        for s, _ in res:
            md.append(f"| {name} | {s['seed']} | {s['end_reason']} | {s['sim_time_s']} | {s['final_margin_mm']:+.2f} | `{s['events']}` |")
            out.append(dict(variant=name, **s))
    md.append("")
    return out


# ===================================================================== 단계: stats
def step_stats(base: dict, mode: str, dt: float, md: list):
    rows = []
    for s, (summ, tr) in base.items():
        d = dwell_stats(tr, dt)
        yg, yh, me, mt = carry_yaw(tr)
        li = next((i for i, r in enumerate(tr) if r["stage"] >= 2), None)
        yaw_lift = tr[li]["yaw_goal_deg"] if li is not None else np.nan
        # 접힘 경계(±45°) 넘김: 시작 접은 yaw 와 들어올림 순간 손 안 yaw 의 부호가 다르고 둘 다 20° 이상
        flip = bool(li is not None and abs(summ["start_yaw_fold_deg"]) >= 20 and abs(yaw_lift) >= 20
                    and np.sign(summ["start_yaw_fold_deg"]) != np.sign(yaw_lift))
        roll_lim = sum(dt for r in tr if r["both"] and (r["q_roll"] >= r["roll_hi"] - 0.01 or r["q_roll"] <= r["roll_lo"] + 0.01))
        rows.append(dict(seed=s, success=summ["success"], end_reason=summ["end_reason"], start_x=summ["start_x"],
                         start_y=summ["start_y"], start_yaw_fold_deg=summ["start_yaw_fold_deg"], **d,
                         yaw_goal_deg=yg, yaw_hand_deg=yh, margin_est_at_release_mm=me, margin_true_at_release_mm=mt,
                         released=release_onset(tr) is not None, yaw_at_lift_deg=yaw_lift, fold_flip=flip,
                         roll_at_limit_s=roll_lim))
    write_csv(OUT / f"episodes_{mode}.csv", rows)
    S = [r for r in rows if r["success"]]; F = [r for r in rows if not r["success"]]
    n_d = [r for r in rows if r["n_dwell"] > 0]
    md.append(f"### {mode}: {len(S)}/{len(rows)} 성공, 종료 원인 " + json.dumps(_count(rows, "end_reason"), ensure_ascii=False))
    md.append(f"- '목표 반경 35 mm 안 잡은 채 ≥1 s' 구간이 있는 에피소드: **{len(n_d)}** (성공 {sum(r['success'] for r in n_d)}, 실패 {sum(not r['success'] for r in n_d)}); "
              f"구간 길이 중앙값 {np.median([r['max_dwell_s'] for r in n_d]) if n_d else 0:.2f} s, 최대 {max([r['max_dwell_s'] for r in n_d], default=0):.2f} s")
    for name, R in (("성공", S), ("실패", F)):
        yg = np.array([abs(r["yaw_goal_deg"]) for r in R if np.isfinite(r["yaw_goal_deg"])])
        me = np.array([r["margin_est_at_release_mm"] for r in R if np.isfinite(r["margin_est_at_release_mm"])])
        mt = np.array([r["margin_true_at_release_mm"] for r in R if np.isfinite(r["margin_true_at_release_mm"])])
        if len(yg):
            md.append(f"- {name} n={len(R)}: |손 안 yaw(목표축)| 중앙값 {np.median(yg):.1f}°, p90 {np.percentile(yg, 90):.1f}°, 최대 {yg.max():.1f}°;  "
                      f"놓기 시작(또는 마지막) 추정 margin 중앙값 {np.median(me):+.2f} mm (p10 {np.percentile(me, 10):+.2f}), 참 margin 중앙값 {np.median(mt):+.2f} mm (p10 {np.percentile(mt, 10):+.2f})")
    fl = [r for r in rows if r["fold_flip"]]; rl = [r for r in rows if r["roll_at_limit_s"] >= 1.0]
    md.append(f"- 파지 중 ±45° 접힘 경계를 넘은 에피소드 {len(fl)} (성공 {sum(r['success'] for r in fl)}): seeds {[r['seed'] for r in fl]};  "
              f"잡은 채 손목 roll 한계에 ≥1 s 붙은 에피소드 {len(rl)} (성공 {sum(r['success'] for r in rl)}): seeds {[r['seed'] for r in rl]}")
    # yaw 구간별 히스토그램
    edges = [0, 10, 20, 30, 46]
    md.append("\n| |손 안 yaw| 구간 | 성공 | 실패 |\n|---|---|---|")
    for lo, hi in zip(edges[:-1], edges[1:]):
        f = lambda R: sum(1 for r in R if np.isfinite(r["yaw_goal_deg"]) and lo <= abs(r["yaw_goal_deg"]) < hi)  # noqa: E731
        md.append(f"| {lo}–{hi}° | {f(S)} | {f(F)} |")
    md.append("")
    return rows


def _count(rows, k):
    d = {}
    for r in rows:
        d[r[k]] = d.get(r[k], 0) + 1
    return d


# ===================================================================== 단계: grid
def rule_trigger_step(rows, p, dt):
    """기준 궤적에서 규칙이 처음 발동할 스텝(없으면 None). ReleaseRule.condition 과 같은 식을 기록값에 적용.
    주의: 기록값은 '행동 후 관측' 이고 규칙은 '행동 전 관측'에 적용되므로 1스텝 어긋나지만, 발동 여부 선별에만 쓴다."""
    acc, prev = 0.0, None
    for i, r in enumerate(rows):
        gp = np.array([r["gp_x"], r["gp_y"], r["gp_z"]])
        sp = 0.0 if prev is None else float(np.linalg.norm(gp - prev)) / dt
        prev = gp
        ok = r["grasped_est"] and r["margin_est_mm"] / 1000 >= p["m"] and sp <= p.get("v", 0.010)
        if p.get("descend"):
            ok = ok and np.hypot(r["est_x"] - 0.39, r["est_y"]) <= GOAL_R
        else:
            ok = ok and gp[2] <= p["h"]
        acc = acc + dt if ok else 0.0
        if acc + 1e-9 >= p["T"]:
            return i
    return None


def step_grid(pool, base: dict, mode: str, grid: list[dict], dt: float, md: list):
    res_rows = []
    base_res = {s: b[0] for s, b in base.items()}
    for p in grid:
        trig = [s for s, (_, tr) in base.items() if rule_trigger_step(tr, p, dt) is not None]
        # 선별 여유: 경계에서 1스텝 어긋날 수 있으므로 조건을 조금 느슨하게 한 경우도 다시 돌린다
        loose = dict(p, m=p["m"] - 0.0005, h=p["h"] + 0.0005, T=max(p["T"] - dt, dt), v=p.get("v", 0.010) * 1.2)
        trig = sorted(set(trig) | {s for s, (_, tr) in base.items() if rule_trigger_step(tr, loose, dt) is not None})
        new = {r[0]["seed"]: r[0] for r in run_many(pool, trig, mode, False, p, None, record=False)} if trig else {}
        allr = [new.get(s, base_res[s]) for s in base]
        fired = sum(1 for s in trig if new[s]["rule_fired"])
        changed_ok = sum(1 for s in trig if new[s]["success"] and not base_res[s]["success"])
        broke = sum(1 for s in trig if base_res[s]["success"] and not new[s]["success"])
        c = _count(allr, "end_reason")
        row = dict(mode=mode, rule="descend+open" if p.get("descend") else "open", m_mm=p["m"] * 1000, h_mm=p["h"] * 1000, T_s=p["T"], v_mps=p.get("v", 0.010),
                   success=sum(r["success"] for r in allr), n=len(allr), timeout_carrying=c.get("timeout_carrying", 0),
                   outside_goal=c.get("outside_goal", 0), dropped=c.get("dropped", 0),
                   drops_total=sum(r["drops"] for r in allr), resimulated=len(trig), fired=fired,
                   fixed=changed_ok, broke=broke,
                   fixed_seeds=" ".join(str(s) for s in trig if new[s]["success"] and not base_res[s]["success"]),
                   broke_seeds=" ".join(str(s) for s in trig if base_res[s]["success"] and not new[s]["success"]))
        res_rows.append(row)
        print(f"[grid {mode} {row['rule']}] m={row['m_mm']:+.1f} h={row['h_mm']:.0f} T={row['T_s']:.1f} → {row['success']}/{row['n']} "
              f"tc={row['timeout_carrying']} og={row['outside_goal']} drop={row['dropped']} fired={fired} fixed={changed_ok} broke={broke}", flush=True)
    return res_rows


# ===================================================================== main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="A_sym_horiz_p90"); ap.add_argument("--which", default="final")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--steps", nargs="*", default=["trace", "cf", "stats", "grid"])
    ap.add_argument("--modes", nargs="*", default=["per_joint", "uniform"])
    ap.add_argument("--procs", type=int, default=3)
    ap.add_argument("--refresh", action="store_true", help="기준 궤적 캐시 무시")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    cfg, model = load_run(a.run, a.which)
    seeds = episode_seeds(cfg, a.quick)
    dt = PickPlaceEnv(config=cfg).dt
    focus = [9, 1034] if 1034 in seeds or not a.quick else [9]
    md = [f"# 문제 4 — 놓지 않음 원인 규명·놓기 보조 규칙 ({a.run} {a.which}{', quick' if a.quick else ''})\n",
          f"에피소드: {len(seeds)} (공식 10 + 추가 {len(seeds) - 10}), 정책·환경 수정 없음(외부 래퍼만).\n"]
    with Pool(a.procs, initializer=_init, initargs=(a.run, a.which)) as pool:
        bases = {m: baseline_traces(pool, sorted(set(seeds) | set(focus)), m, refresh=a.refresh) for m in a.modes}
        if "trace" in a.steps or "cf" in a.steps:
            cf = step_trace_cf(pool, cfg, model, focus, bases["per_joint"], bases.get("uniform"), md)
            write_csv(OUT / "cf_offline.csv", cf)
            write_csv(OUT / "cf_closed_loop.csv", closed_loop_cf(pool, focus, md))
            # 성공 에피소드의 놓기 시작 추정 margin = 정책이 실제로 쓰는 문턱
            on = [(s, tr[release_onset(tr) - 1]) for s, (sm, tr) in bases["per_joint"].items()
                  if sm["success"] and release_onset(tr) is not None]
            me = np.array([r["margin_est_mm"] for _, r in on]); ins = np.array([r["est_inside"] for _, r in on])
            mt = np.array([r["margin_true_mm"] for _, r in on])
            if len(me):
                md.append(f"### 정책의 실제 놓기 문턱 (per_joint 성공 {len(me)}회, 놓기 시작 직전 스텝)\n")
                md.append(f"- 추정 margin: 최소 {me.min():+.2f}, p10 {np.percentile(me, 10):+.2f}, 중앙값 {np.median(me):+.2f} mm;  est_inside=1 비율 {ins.mean() * 100:.0f}%")
                md.append(f"- 참 margin: 최소 {mt.min():+.2f}, p10 {np.percentile(mt, 10):+.2f}, 중앙값 {np.median(mt):+.2f} mm\n")
        if "stats" in a.steps:
            md.append("## 2. 110회 맴돎 구간·손 안 yaw 통계\n")
            for m in a.modes:
                step_stats({s: bases[m][s] for s in seeds}, m, dt, md)
        if "grid" in a.steps:
            ms = [-0.006, -0.002, 0.0, 0.001, 0.003] if not a.quick else [-0.006, 0.0]
            hs = [0.016, 0.040] if not a.quick else [0.040]
            Ts = [0.5, 1.0] if not a.quick else [1.0]
            grid = [dict(m=m, h=h, T=T) for m in ms for h in hs for T in Ts]
            # 내려놓기 보조(descend): 목표 반경 안에서 정지 T 초 → 수직 하강 후 열림
            grid += [dict(m=m, h=0.016, T=T, descend=True) for m in ([-0.006, 0.0, 0.003] if not a.quick else [-0.006, 0.0])
                     for T in ([1.0, 2.0] if not a.quick else [1.0])]
            md.append("## 3. 놓기 보조 규칙 격자\n")
            md.append("규칙: 잡힘(그리퍼 각도) ∧ 추정 margin ≥ m ∧ gp_z ≤ h ∧ |v_gp| ≤ 10 mm/s 가 T 초 지속 → 열림 래치 + 팔 정지 "
                      "(q_grip ≥ 0.40 또는 0.85 s, 이후 0.15 s 안정화).\n")
            allg = []
            for m in a.modes:
                b = {s: bases[m][s] for s in seeds}
                base_ok = sum(v[0]["success"] for v in b.values()); c = _count([v[0] for v in b.values()], "end_reason")
                allg.append(dict(mode=m, rule="off", m_mm="", h_mm="", T_s="", v_mps="", success=base_ok, n=len(b),
                                 timeout_carrying=c.get("timeout_carrying", 0), outside_goal=c.get("outside_goal", 0),
                                 dropped=c.get("dropped", 0), drops_total=sum(v[0]["drops"] for v in b.values()),
                                 resimulated=0, fired=0, fixed=0, broke=0, fixed_seeds="", broke_seeds=""))
                allg += step_grid(pool, b, m, grid, dt, md)
            write_csv(OUT / "release_rule_grid.csv", allg)
            md.append("| env | 규칙 | m [mm] | h [mm] | T [s] | 성공 | timeout_carrying | outside_goal | dropped(종료) | 발동 ep | 고침 | 망침 |\n|---|---|---|---|---|---|---|---|---|---|---|---|")
            for r in allg:
                md.append(f"| {r['mode']} | {r['rule']} | {r['m_mm']} | {r['h_mm']} | {r['T_s']} | {r['success']}/{r['n']} | {r['timeout_carrying']} | "
                          f"{r['outside_goal']} | {r['dropped']} | {r['fired']} | {r['fixed']} {r['fixed_seeds']} | {r['broke']} {r['broke_seeds']} |")
            md.append("")
    name = "report_quick.md" if a.quick else "report.md"
    (OUT / name).write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))
    print(f"saved {OUT / name}")


if __name__ == "__main__":
    main()
