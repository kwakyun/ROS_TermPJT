"""정책 학습 (Stable-Baselines3 PPO 기본 + BC 워밍업 / SAC 선택).

예) python -m pickplace.train --exp config/exp_A_base.yaml --run A_base_v4
    python -m pickplace.train --exp config/exp_A_sym.yaml  --run A_sym_v4
    python -m pickplace.train --exp config/exp_B_dr.yaml   --run B_dr_v4
    빠른 동작 확인: --steps 16384
    미세조정(docs/26 C): --init-from runs/A_front_v1_r1/policy_best.zip  (가중치 이어받기, 정규화는 1층에 접혀 있음)

새 키 (W10, 기본값 = 기존 동작):
  training.bc_decay_frac       BC 앵커 계수를 bc_anchor_start → 0 으로 전체 스텝의 앞 비율 동안 선형 감쇠 (0/없음 = 기존 start→end)
  curriculum.servo_ramp_frac   서보 결함 강도 0 → 1 을 전체 스텝의 앞 비율 동안 선형 (env.set_servo_strength). 없음 = 항상 1

산출물 runs/<run>/ : run_config.yaml, policy_final.zip, policy_best.zip, checkpoints/,
                    monitor/*.csv(학습 곡선), eval_history.csv, tensorboard/
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import time
from pathlib import Path

import numpy as np
import yaml

from .env import ROOT, PickPlaceEnv, load_config
from .geometry import align_error, bottom_corners, fold_quarter, region_margin
from .controller import pitch_at
from .kinematics import GRIPPER_INDEX, SHOULDER_XY
from .observation import est_goal_margin


def make_env_fn(cfg: dict, rank: int, seed: int, monitor_dir: Path):
    def _init():
        from stable_baselines3.common.monitor import Monitor
        env = PickPlaceEnv(config=cfg)
        env.reset(seed=seed + rank)
        return Monitor(env, filename=str(monitor_dir / f"env{rank}"),
                       info_keywords=("is_success", "end_reason", "max_stage"))
    return _init


def quick_eval(model, cfg: dict, episodes: int, seed: int, vec_norm=None) -> dict:
    """학습 중 검증: 고정 seed 집합(공식 Seed 0~9와 겹치지 않음), 전체 범위·결정적 행동."""
    env = PickPlaceEnv(config=cfg)
    succ, stages = 0, []
    for i in range(episodes):
        obs, _ = env.reset(seed=seed + i)
        done = False
        while not done:
            obs_in = vec_norm.normalize_obs(obs) if (vec_norm is not None and vec_norm.norm_obs) else obs
            act, _ = model.predict(obs_in, deterministic=True)
            obs, _, term, trunc, info = env.step(act)
            done = term or trunc
        succ += info["is_success"]
        stages.append(info["max_stage"])
    env.close()
    return {"success_rate": succ / episodes, "mean_max_stage": float(np.mean(stages))}


CARRY_Z = 0.040


def markov_demo_action(env: PickPlaceEnv, state: dict | None = None) -> np.ndarray:
    """관절 속도비 보존(XY cap 0.35)·중앙 파지·무드리프트 해제·경계 복구 적용 시연 전문가."""
    if state is None:
        state = {"carry": False, "releasing": False, "settled": 0}
    q = env.joint_q()
    f = env.kin.fk(q)
    gp, gyaw = f["grasp_point"], f["gripper_yaw"]
    cube = env.cube_pos()
    crot = env.cube_rot()
    corners = bottom_corners(cube, crot, env.half)
    margin = region_margin(corners, env.goal_xy, env.goal_half)
    a = np.zeros(5, dtype=np.float32)

    def move_to(target: np.ndarray, gain: float = 1.0) -> np.ndarray:
        return np.clip(gain * (target - gp) / env.act_scale[:3], -1.0, 1.0)

    e = align_error(env.cube_yaw(), gyaw)
    yaw45 = fold_quarter(env.cube_yaw())
    grasp_pt = cube
    d_gp_cube_xy = float(np.linalg.norm(gp[:2] - grasp_pt[:2]))
    d_gp_cube = float(np.linalg.norm(gp - grasp_pt))
    gq = float(q[GRIPPER_INDEX])

    if env.tracker.stage == 3 and margin >= 0.004:
        state["settled"] = state.get("settled", 0) + 1
    else:
        state["settled"] = 0

    if state.get("releasing", False) or state["settled"] >= 3:
        if gq >= 0.50 and margin < 0.001:
            state["releasing"] = False
            state["carry"] = False
            state["settled"] = 0
        else:
            state["carry"] = False
            state["releasing"] = True
            if gq < 0.50:
                a[:4] = 0.0
                a[4] = -1.0
            else:
                a[:3] = move_to(np.array([gp[0], gp[1], 0.08]))
                a[4] = -1.0
            return a

    gripped = env.grip_closed_cmd and (-0.06 < gq < 0.10)
    if not gripped:
        state["carry"] = False
    if gripped:
        a[4] = 1.0
        grasp_off = np.clip(cube[:2] - gp[:2], -0.015, 0.015)
        place_xy = env.goal_xy - grasp_off
        place_xy[0] = min(place_xy[0], 0.391)
        d_target_xy = float(np.linalg.norm(gp[:2] - place_xy))
        if gp[2] >= CARRY_Z - 0.004:
            state["carry"] = True
        if not state["carry"]:
            a[:3] = move_to(np.array([gp[0], gp[1], CARRY_Z]), gain=0.8)
        elif d_target_xy > 0.010 or abs(yaw45) > 0.14:
            tgt = np.array([place_xy[0], place_xy[1], CARRY_Z])
            cap = 0.12 if gp[2] < CARRY_Z - 0.006 else 0.35
            dxy = tgt[:2] - gp[:2]
            nxy = float(np.linalg.norm(dxy))
            if nxy > 1e-6:
                step_xy = dxy / nxy * min(nxy, cap * env.act_scale[0])
                a[:2] = np.clip(step_xy / env.act_scale[:2], -cap, cap)
            a[2] = float(np.clip((tgt[2] - gp[2]) / env.act_scale[2], -1.0, 1.0))
            a[3] = float(np.clip(-0.7 * yaw45 / env.act_scale[3], -1.0, 1.0))
        else:
            a[:3] = move_to(np.array([place_xy[0], place_xy[1], env.rest_z - 0.003]))
            a[3] = float(np.clip(-0.7 * yaw45 / env.act_scale[3], -1.0, 1.0))
        return a

    dz_gp_cube = abs(float(gp[2] - grasp_pt[2]))
    can_close = (d_gp_cube_xy < 0.006 and dz_gp_cube < 0.010) if cube[0] > 0.365 else (d_gp_cube < 0.007)
    if can_close and abs(e) < 0.08:
        a[:3] = move_to(grasp_pt, gain=0.5)
        a[3] = float(np.clip(0.5 * e / env.act_scale[3], -1.0, 1.0))
        a[4] = 1.0
    elif d_gp_cube_xy < 0.010 and abs(e) < 0.08:
        a[:3] = move_to(grasp_pt)
        a[3] = float(np.clip(0.5 * e / env.act_scale[3], -1.0, 1.0))
        a[4] = -1.0
    else:
        a[:3] = move_to(cube + np.array([0.0, 0.0, 0.05]))
        a[3] = float(np.clip(0.5 * e / env.act_scale[3], -1.0, 1.0))
        a[4] = -1.0
    return a


FRONT_CARRY_Z = 0.045
FRONT_DEMO = {"pre_back_m": 0.060, "pre_up_m": 0.030, "approach_mps": 0.03, "transit_mps": 0.10,
              "settle_steps": 6, "close_steps": 24, "lift_mps": 0.03, "carry_mps": 0.06, "lower_mps": 0.04,
              "retry": 1, "min_back_m": 0.030}


def front_const_radius(ap: dict) -> float:
    """pitch 표에서 최소 pitch(=파지 pitch) 구간이 시작되는 반경. 표가 없으면 0 (어디서나 상수)."""
    t = ap.get("pitch_table") or []
    if not t:
        return 0.0
    pmin = min(p for _, p in t)
    return float(min(r for r, p in t if p <= pmin + 1e-9))


def new_front_state() -> dict:
    return {"phase": "pre", "t": 0, "retries": 0, "prev_g": None}


def front_demo_action(env: PickPlaceEnv, st: dict | None = None) -> np.ndarray:
    """앞쪽 비스듬 접근 시연 전문가 (W2 tools/front_grasp_design.run_trial 상태기계를 Cartesian 행동으로 옮김).

    사전자세(접근축 뒤 60 mm·위 30 mm) → 직선 접근 30 mm/s → 멈춤(오차 < 1 mm 6스텝) → 닫기(팔 정지)
    → 잡힘 확인(q_grip > grasp_detect_rad) → 같은 pitch 로 수직 상승 → 운반 → 내려놓기 → 열기 → 뒤·위로 후퇴.
    잡힘 실패 시 열고 접근축 뒤 40 mm·위 20 mm 후퇴 후 재접근(1회). 시뮬 참값 사용(시연 전용).
    """
    if st is None:
        st = new_front_state()
    P = FRONT_DEMO
    q = env.joint_q()
    gp = env.kin.fk(q)["grasp_point"]
    cube = env.cube_pos()
    gq = float(q[GRIPPER_INDEX])
    a = np.zeros(5, dtype=np.float32)

    def move_lin(target, v: float) -> np.ndarray:
        d = np.asarray(target, float) - gp
        n = float(np.linalg.norm(d))
        if n < 1e-9:
            return np.zeros(3)
        step = d / n * min(n, v * env.dt)
        return np.clip(step / env.act_scale[:3], -1.0, 1.0)

    def axis_for(xy) -> np.ndarray:
        h = np.asarray(xy[:2], float) - SHOULDER_XY
        h /= np.linalg.norm(h) + 1e-12
        p = np.radians(pitch_at(env.mapper.ap, xy))
        return np.array([np.cos(p) * h[0], np.cos(p) * h[1], -np.sin(p)])

    ph = st["phase"]
    st["t"] += 1
    if ph in ("pre", "approach", "settle"):
        if "grasp_xy" not in st or ph == "pre":
            st["grasp_xy"] = cube[:2].copy()            # 측정(참값) 위치를 사전자세 진입 때 고정
        ax = axis_for(st["grasp_xy"])
        p_grasp = np.array([st["grasp_xy"][0], st["grasp_xy"][1], env.rest_z])
        # 사전자세는 pitch 가 파지 pitch 와 같은 구간(r ≥ front_const_radius)에 둔다 → 직선 접근 내내 pitch 일정
        r_cube = float(np.linalg.norm(st["grasp_xy"] - SHOULDER_XY))
        hcos = float(np.linalg.norm(ax[:2]))
        back = float(np.clip((r_cube - front_const_radius(env.mapper.ap)) / max(hcos, 1e-6),
                             P["min_back_m"], P["pre_back_m"]))
        p_pre = p_grasp - back * ax + np.array([0.0, 0.0, P["pre_up_m"]])
        a[4] = -1.0
        if ph == "pre":
            a[:3] = move_lin(p_pre, P["transit_mps"])
            if np.linalg.norm(gp - p_pre) < 0.003:
                st.update(phase="approach", t=0)
        elif ph == "approach":
            a[:3] = move_lin(p_grasp, P["approach_mps"])
            if np.linalg.norm(gp - p_grasp) < 0.001 or st["t"] > 120:
                st.update(phase="settle", t=0)
        else:
            a[:3] = move_lin(p_grasp, P["approach_mps"])
            if st["t"] >= P["settle_steps"]:
                st.update(phase="close", t=0, prev_g=gq)
        return a
    if ph == "close":
        a[4] = 1.0
        stalled = st["t"] > 6 and abs(gq - st["prev_g"]) < 0.002
        st["prev_g"] = gq
        if stalled or st["t"] >= P["close_steps"]:
            if gq > float(env.cfg["robot"]["grasp_detect_rad"]):
                st.update(phase="lift", t=0, lift_xy=gp[:2].copy())
            else:
                st.update(phase="back", t=0)
        return a
    if ph == "back":
        ax = axis_for(st["grasp_xy"])
        a[4] = -1.0
        if gq < 0.45:
            return a                                     # 먼저 연다(팔 정지)
        if "back_target" not in st:
            st["back_target"] = gp - 0.04 * ax + np.array([0.0, 0.0, 0.02])
        a[:3] = move_lin(st["back_target"], P["approach_mps"])
        if np.linalg.norm(gp - st["back_target"]) < 0.003:
            st.pop("back_target", None)
            st["retries"] += 1
            st.update(phase="pre", t=0)
        return a
    grasp_off = cube[:2] - gp[:2]
    place_xy = env.goal_xy - np.clip(grasp_off, -0.015, 0.015)
    if ph == "lift":
        a[4] = 1.0
        a[:3] = move_lin([st["lift_xy"][0], st["lift_xy"][1], FRONT_CARRY_Z], P["lift_mps"])
        if gp[2] >= FRONT_CARRY_Z - 0.003:
            st.update(phase="carry", t=0)
        return a
    if ph == "carry":
        a[4] = 1.0
        a[:3] = move_lin([place_xy[0], place_xy[1], FRONT_CARRY_Z], P["carry_mps"])
        if np.linalg.norm(gp[:2] - place_xy) < 0.002:
            st.update(phase="lower", t=0)
        return a
    if ph == "lower":
        a[4] = 1.0
        a[:3] = move_lin([place_xy[0], place_xy[1], env.rest_z - 0.002], P["lower_mps"])
        if env.tracker.stage >= 3 or gp[2] < env.rest_z + 0.0005:
            st.update(phase="open", t=0)
        return a
    if ph == "open":
        a[4] = -1.0
        if gq > 0.45 or st["t"] > 25:
            st.update(phase="retreat", t=0, retreat_from=gp.copy())
        return a
    # retreat: 접근축 뒤로 40 mm, 위로 40 mm
    a[4] = -1.0
    ax = axis_for(st["retreat_from"][:2])
    tgt = st["retreat_from"] - 0.04 * np.array([ax[0], ax[1], 0.0]) / (np.linalg.norm(ax[:2]) + 1e-12) + np.array([0, 0, 0.04])
    a[:3] = move_lin(tgt, P["lower_mps"])
    return a


def demo_expert(env: PickPlaceEnv):
    """설정의 접근 방식에 맞는 시연 전문가 (act_fn(env, state), new_state())."""
    if env.mapper.front:
        return front_demo_action, new_front_state
    return markov_demo_action, (lambda: {"carry": False, "releasing": False, "settled": 0})


def collect_demo_transitions(
    cfg: dict, n_episodes: int, seed_start: int = 20000, markov: bool = True,
    recovery_episodes: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, int]:
    """성공 시연 궤적 및 할인수익 수집(시드 20000+, DR 시 관측 오염은 제거해 물리 DR만 유지)."""
    import mujoco
    from tools.scripted_check import scripted_action

    gamma = float(cfg["training"]["gamma"])
    demo_cfg = copy.deepcopy(cfg)
    if demo_cfg.get("randomization", {}).get("enabled", False):
        dr = demo_cfg["randomization"]
        dr["obs_pos_bias_m"] = 0.0
        dr["obs_pos_noise_m"] = 0.0
        dr["obs_yaw_bias_rad"] = 0.0
        dr["obs_yaw_noise_rad"] = 0.0
        dr["obs_delay_steps"] = [0, 0]
        dr["obs_dropout_prob"] = 0.0
        dr["occlusion_radius_m"] = 0.0
    # 서보 불감대 DR 은 시연에서 뺀다: 시연 전문가의 느린 직선 접근(1.5 mm/스텝)은 불감대에서 멈춘다.
    # 불감대 대응(큰 증분)은 RL 단계에서 DR 로 배운다. 키가 없으면 아무것도 바뀌지 않는다.
    demo_cfg.get("randomization", {}).pop("joint_deadband_range", None)
    demo_cfg.get("sim", {}).pop("joint_deadband_rad", None)
    # 실물형 서보(sim.servo_preset)와 그 DR 도 같은 이유로 뺀다 (Jetson 틱 주기 모델은 결함이 아니라 유지)
    for sec, key in (("sim", "servo_preset"), ("randomization", "servo_fit_scale"),
                     ("randomization", "servo_unmeasured_range")):
        demo_cfg.get(sec, {}).pop(key, None)
    env = PickPlaceEnv(config=demo_cfg)
    env.set_curriculum(1.0)
    expert_fn, expert_init = demo_expert(env)
    obs_l, next_l, act_l, rew_l, done_l, ret_l = [], [], [], [], [], []
    ok_eps = 0
    last_s = seed_start
    max_attempts = max(n_episodes * 5, 100)
    for s in range(seed_start, seed_start + max_attempts):
        last_s = s
        obs, _ = env.reset(seed=s)
        phase = {"name": "above", "t": 0}
        expert_state = expert_init()
        ep: list[tuple[np.ndarray, np.ndarray, np.ndarray, float, float]] = []
        done = False
        info: dict = {}
        ep_steps = 0
        while not done and (not markov or ep_steps < 340):
            raw_act = (expert_fn(env, expert_state) if markov else scripted_action(env, phase)).astype(np.float32)
            act = np.clip(raw_act, -1.0 if markov else -0.85, 1.0 if markov else 0.85).astype(np.float32)
            next_obs, rew, term, trunc, info = env.step(act)
            done = bool(term or trunc)
            ep.append((obs.astype(np.float32), next_obs.astype(np.float32), act, float(rew), float(done)))
            obs = next_obs
            ep_steps += 1
        if info.get("is_success") and (not markov or int(info.get("drops", 0)) == 0):
            rets = np.zeros(len(ep), dtype=np.float32)
            g = 0.0
            for idx in range(len(ep) - 1, -1, -1):
                g = ep[idx][3] + gamma * g
                rets[idx] = g
            for (o, no, a, r, d), ret_val in zip(ep, rets):
                obs_l.append(o); next_l.append(no); act_l.append(a)
                rew_l.append(r); done_l.append(d); ret_l.append(float(ret_val))
            ok_eps += 1
            if ok_eps >= n_episodes:
                break
    rec_eps = 0
    if markov and recovery_episodes > 0:
        rng = np.random.default_rng(seed_start + 50000)
        for attempt in range(max(recovery_episodes * 6, 120)):
            if rec_eps >= recovery_episodes:
                break
            rx, ry, ryaw = float(env.goal_xy[0]), float(env.goal_xy[1]), 0.0
            for _ in range(100):
                rx = float(env.goal_xy[0] + rng.uniform(-0.032, 0.020))
                ry = float(env.goal_xy[1] + rng.uniform(-0.032, 0.032))
                ryaw = float(rng.uniform(-np.pi, np.pi))
                m0 = est_goal_margin(np.array([rx, ry]), ryaw, env.goal_xy, env.half, env.goal_half)
                if -0.030 <= m0 <= -0.0005:
                    break
            obs, _ = env.reset(seed=seed_start + 10000 + attempt, options={"cube_xy": [rx, ry], "cube_yaw": ryaw})
            hover_xyz = np.array([
                float(np.clip(rx + rng.uniform(-0.015, 0.015), 0.34, 0.41)),
                float(np.clip(ry + rng.uniform(-0.015, 0.015), -0.06, 0.06)),
                float(rng.uniform(0.060, 0.095)),
            ])
            q_hov, ik_err, ik_ok = env.mapper.solve(env.joint_q(), hover_xyz)
            if ik_err < 0.005 and ik_ok:
                if not env.mapper.front:                 # 앞 접근은 roll 을 IK 가 정한다
                    ready_roll = float(demo_cfg["robot"].get("ready_wrist_roll_rad", 0.0))
                    lo_r, hi_r = env.kin.ranges[4]
                    q_hov[4] = float(np.clip(ready_roll + float(rng.uniform(-0.5, 0.5)), lo_r, hi_r))
                q_hov[5] = float(demo_cfg["robot"]["gripper_open_rad"])
                env.data.qpos[env.jq] = q_hov
                env.data.ctrl[env.act] = q_hov
                env.cmd = q_hov.copy()
                env.policy_target = q_hov.copy()
                mujoco.mj_forward(env.model, env.data)
            env.steps = int(rng.integers(80, 220))
            env.estimator.reset()
            obs = env._observe()
            expert_state = expert_init()
            ep = []
            done = False
            info = {}
            ep_steps = 0
            while not done and ep_steps < 350:
                act = np.clip(expert_fn(env, expert_state).astype(np.float32), -1.0, 1.0).astype(np.float32)
                next_obs, rew, term, trunc, info = env.step(act)
                done = bool(term or trunc)
                ep.append((obs.astype(np.float32), next_obs.astype(np.float32), act, float(rew), float(done)))
                obs = next_obs
                ep_steps += 1
            if info.get("is_success") and int(info.get("drops", 0)) == 0:
                rets = np.zeros(len(ep), dtype=np.float32)
                g = 0.0
                for idx in range(len(ep) - 1, -1, -1):
                    g = ep[idx][3] + gamma * g
                    rets[idx] = g
                for (o, no, a, r, d), ret_val in zip(ep, rets):
                    obs_l.append(o); next_l.append(no); act_l.append(a)
                    rew_l.append(r); done_l.append(d); ret_l.append(float(ret_val))
                rec_eps += 1
    env.close()
    print(
        f"[demo] collected {len(obs_l)} transitions from {ok_eps}/{n_episodes} standard + "
        f"{rec_eps}/{recovery_episodes} recovery episodes (seeds {seed_start}..{last_s}, markov={markov})",
        flush=True,
    )
    return (
        np.asarray(obs_l, dtype=np.float32),
        np.asarray(next_l, dtype=np.float32),
        np.asarray(act_l, dtype=np.float32),
        np.asarray(rew_l, dtype=np.float32),
        np.asarray(done_l, dtype=np.float32),
        np.asarray(ret_l, dtype=np.float32),
        ok_eps,
        last_s,
    )


def obs_norm_min_var(obs_dim: int, spec) -> np.ndarray:
    """관측 정규화 분산 하한 벡터 (training.obs_norm_min_std: None/False | 'physical' | float > 0)."""
    if spec is None or (isinstance(spec, (bool, np.bool_)) and not bool(spec)):
        return np.full(obs_dim, 1e-6, dtype=np.float64)
    if spec == "physical":
        var = np.full(obs_dim, 1e-6, dtype=np.float64)
        var[0:6] = 0.05 ** 2
        var[9:11] = 0.10 ** 2
        var[14:16] = 0.10 ** 2
        var[25:obs_dim] = 0.05 ** 2
        return var
    if (
        isinstance(spec, (int, float, np.integer, np.floating))
        and not isinstance(spec, (bool, np.bool_))
        and np.isfinite(float(spec))
        and float(spec) > 0.0
    ):
        return np.full(obs_dim, float(spec) ** 2, dtype=np.float64)
    raise ValueError(f"invalid obs_norm_min_std: {spec!r}")


def save_folded_ppo(model, vec_norm, path: Path, min_var: np.ndarray | None = None) -> None:
    """VecNormalize 통계를 PPO 1층 가중치·편향에 병합해 표준 PPO.load() 호환 파일로 저장한다."""
    import torch

    if vec_norm is None or not vec_norm.norm_obs:
        model.save(str(path))
        return

    orig_state = {k: v.detach().clone() for k, v in model.policy.state_dict().items()}
    mean = torch.as_tensor(vec_norm.obs_rms.mean, dtype=torch.float32, device=model.device)
    var = torch.as_tensor(vec_norm.obs_rms.var, dtype=torch.float32, device=model.device)
    if min_var is not None:
        var = torch.maximum(var, torch.as_tensor(min_var, dtype=torch.float32, device=model.device))
    inv_std = 1.0 / torch.sqrt(var + float(vec_norm.epsilon))

    try:
        with torch.no_grad():
            for layer in (model.policy.mlp_extractor.policy_net[0], model.policy.mlp_extractor.value_net[0]):
                w_new = layer.weight * inv_std.unsqueeze(0)
                b_new = layer.bias - (w_new @ mean)
                layer.weight.copy_(w_new)
                layer.bias.copy_(b_new)
        model.save(str(path))
    finally:
        model.policy.load_state_dict(orig_state)


def bc_decay_coef(t: int, total: int, start: float, frac: float) -> float:
    """training.bc_decay_frac: BC 앵커 계수 start → 0 을 앞 frac×total 스텝 동안 선형, 이후 0."""
    return float(start) * max(0.0, 1.0 - float(t) / max(1.0, float(frac) * float(total)))


def servo_ramp_strength(t: int, total: int, frac) -> float:
    """curriculum.servo_ramp_frac: 서보 결함 강도 0 → 1 을 앞 frac×total 스텝 동안 선형. frac 없음/0 → 1."""
    if not frac:
        return 1.0
    return float(min(1.0, float(t) / max(1.0, float(frac) * float(total))))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", nargs="*", default=[], help="덮어쓸 실험 설정 yaml (순서대로)")
    ap.add_argument("--run", required=True, help="runs/ 아래 폴더 이름")
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--n-envs", type=int, default=None)
    ap.add_argument("--demo-episodes", type=int, default=None, help="시연 워밍업/버퍼용 성공 시연 수")
    ap.add_argument("--drop-penalty", type=float, default=None, help="운반 중 낙하 1회당 감점 덮어쓰기")
    ap.add_argument("--resume", default=None, help="이어 학습할 policy zip")
    ap.add_argument("--init-from", default=None,
                    help="미세조정 시작 가중치 policy zip (PPO, save_folded_ppo 형식). 새 run·새 하이퍼파라미터·BC 사전학습 생략")
    args = ap.parse_args()
    if args.init_from and args.resume:
        raise ValueError("--init-from 과 --resume 은 함께 쓸 수 없습니다")

    import torch
    from stable_baselines3.common.callbacks import BaseCallback, CallbackList, CheckpointCallback
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize
    from .rl import AnchoredPPO, DemoMixReplayBuffer, LayerNormSACPolicy, StableSAC

    cfg = load_config(*args.exp)
    if args.drop_penalty is not None:
        cfg["reward"]["drop_penalty"] = float(args.drop_penalty)
    tr = cfg["training"]
    steps = int(args.steps or tr["total_timesteps"])
    seed = int(args.seed if args.seed is not None else tr["seed"])
    n_envs = int(args.n_envs or tr["n_envs"])
    demo_episodes = int(args.demo_episodes if args.demo_episodes is not None else tr.get("demo_episodes", 0))
    demo_ratio = float(tr.get("demo_ratio", 0.25))
    demo_anneal_fraction = float(tr.get("demo_anneal_fraction", 0.7))
    torch.set_num_threads(int(tr.get("torch_threads", 2)))

    run_dir = ROOT / "runs" / args.run
    if run_dir.exists() and not args.resume:
        raise FileExistsError(f"{run_dir} 가 이미 있습니다. --run 이름을 바꾸세요.")
    (run_dir / "monitor").mkdir(parents=True, exist_ok=True)
    (run_dir / "checkpoints").mkdir(exist_ok=True)
    cfg["_effective"] = {"steps": steps, "seed": seed, "n_envs": n_envs, "demo_episodes": demo_episodes, "exp": args.exp}
    if args.init_from:
        cfg["_effective"]["init_from"] = str(args.init_from)
    (run_dir / "run_config.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False),
                                              encoding="utf-8")

    fns = [make_env_fn(cfg, i, seed * 1000 + 100000, run_dir / "monitor") for i in range(n_envs)]
    base_venv = SubprocVecEnv(fns) if n_envs > 1 else DummyVecEnv(fns)
    base_venv.seed(seed)

    algo = tr["algorithm"].lower()
    vec_norm = None
    obs_min_var = None
    train_env = base_venv

    if algo == "sac":
        policy_kwargs = {"net_arch": list(tr["net_arch"])}
        if args.resume:
            model = StableSAC.load(args.resume, env=train_env, device=tr["device"])
        else:
            rb_cls = DemoMixReplayBuffer if demo_episodes > 0 else None
            model = StableSAC(
                LayerNormSACPolicy, train_env, learning_rate=tr["learning_rate"], buffer_size=tr["buffer_size"],
                learning_starts=tr["learning_starts"], batch_size=tr["batch_size"], gamma=tr["gamma"],
                tau=tr["tau"], ent_coef=tr["ent_coef"], train_freq=tr["train_freq"],
                gradient_steps=tr["gradient_steps"], policy_kwargs=policy_kwargs,
                replay_buffer_class=rb_cls, seed=seed, device=tr["device"],
                tensorboard_log=str(run_dir / "tensorboard"), verbose=1,
            )
            if demo_episodes > 0 and isinstance(model.replay_buffer, DemoMixReplayBuffer):
                d_obs, d_next, d_act, d_rew, d_done, _, ok_eps, _ = collect_demo_transitions(
                    cfg, demo_episodes, markov=False
                )
                model.replay_buffer.set_demos(d_obs, d_next, d_act, d_rew, d_done, demo_ratio=demo_ratio)
                print(f"[demo] loaded {len(d_obs)} transitions into DemoMixReplayBuffer ({ok_eps} eps, ratio={demo_ratio})",
                      flush=True)
    elif algo == "ppo":
        p = tr["ppo"]
        # 저장 정책은 관측 정규화를 1층에 접어 두었으므로(save_folded_ppo) 이어받을 때는 관측 정규화를 끈다
        vec_norm = VecNormalize(
            base_venv, norm_obs=not bool(args.resume or args.init_from), norm_reward=True,
            clip_obs=100.0, clip_reward=10.0, gamma=float(tr["gamma"]),
        )
        train_env = vec_norm
        obs_min_var = obs_norm_min_var(int(train_env.observation_space.shape[0]), tr.get("obs_norm_min_std"))
        lr_start = float(tr["learning_rate"])
        lr_end = lr_start * 0.2
        lin_lr = lambda rem: float(lr_end + (lr_start - lr_end) * rem)  # noqa: E731
        policy_kwargs = {"net_arch": dict(pi=list(tr["net_arch"]), vf=list(tr["net_arch"]))}
        if args.resume:
            model = AnchoredPPO.load(args.resume, env=train_env, device=tr["device"])
        else:
            model = AnchoredPPO(
                "MlpPolicy", train_env, learning_rate=lin_lr, n_steps=int(p["n_steps"]),
                batch_size=int(p["batch_size"]), n_epochs=int(p["n_epochs"]), gamma=float(tr["gamma"]),
                gae_lambda=float(p["gae_lambda"]), clip_range=float(p["clip_range"]),
                target_kl=float(p.get("target_kl", 0.015)), ent_coef=float(p["ent_coef"]),
                vf_coef=float(p.get("vf_coef", 0.5)), max_grad_norm=float(p.get("max_grad_norm", 0.5)),
                policy_kwargs=policy_kwargs, seed=seed, device=tr["device"],
                tensorboard_log=str(run_dir / "tensorboard"), verbose=1,
            )
            if args.init_from:
                # 가중치(정책·가치·log_std)만 이어받는다. 옵티마이저 상태는 새로 시작(새 lr 스케줄)
                init_path = Path(args.init_from)
                init_path = init_path if init_path.is_absolute() else ROOT / init_path
                ref = AnchoredPPO.load(str(init_path), device=tr["device"])
                if ref.observation_space.shape != train_env.observation_space.shape:
                    raise ValueError(f"--init-from obs shape {ref.observation_space.shape} != env "
                                     f"{train_env.observation_space.shape}")
                model.policy.load_state_dict(ref.policy.state_dict())
                del ref
                print(f"[init] weights from {init_path}", flush=True)
                if demo_episodes > 0:
                    # BC 앵커 데이터만 (사전학습 없음). 정책 입력 = 원시 관측 (정규화 접힘)
                    d_obs, _, d_act, _, _, d_ret, ok_eps, _ = collect_demo_transitions(
                        cfg, demo_episodes, markov=True,
                        recovery_episodes=int(tr.get("recovery_demo_episodes", 0)),
                    )
                    vec_norm.ret_rms.mean = float(d_ret.mean())        # 원 학습과 같은 보상 정규화 출발점
                    vec_norm.ret_rms.var = max(float(d_ret.var()), 1.0)
                    vec_norm.ret_rms.count = float(len(d_ret))
                    model.set_bc_anchor(
                        torch.as_tensor(d_obs, dtype=torch.float32, device=model.device),
                        torch.as_tensor(d_act, dtype=torch.float32, device=model.device),
                        coef_start=float(p.get("bc_anchor_start", 0.35)),
                        coef_end=float(p.get("bc_anchor_end", 0.05)),
                    )
                    print(f"[init] bc anchor {len(d_obs)} transitions ({ok_eps} eps)", flush=True)
            elif demo_episodes > 0:
                d_obs, _, d_act, _, _, d_ret, ok_eps, _ = collect_demo_transitions(
                    cfg, demo_episodes, markov=True,
                    recovery_episodes=int(tr.get("recovery_demo_episodes", 0)),
                )
                vec_norm.obs_rms.mean = d_obs.mean(axis=0).astype(np.float64)
                vec_norm.obs_rms.var = np.maximum(d_obs.var(axis=0).astype(np.float64), obs_min_var)
                vec_norm.obs_rms.count = 1e9
                vec_norm.ret_rms.mean = float(d_ret.mean())
                vec_norm.ret_rms.var = max(float(d_ret.var()), 1.0)
                vec_norm.ret_rms.count = float(len(d_ret))

                obs_mean = torch.as_tensor(vec_norm.obs_rms.mean, dtype=torch.float32, device=model.device)
                obs_std = torch.sqrt(
                    torch.as_tensor(vec_norm.obs_rms.var, dtype=torch.float32, device=model.device) + float(vec_norm.epsilon)
                )
                ret_std = float(np.sqrt(vec_norm.ret_rms.var + float(vec_norm.epsilon)))

                X = torch.as_tensor(d_obs, dtype=torch.float32, device=model.device)
                Y = torch.as_tensor(d_act, dtype=torch.float32, device=model.device)
                G = torch.as_tensor(d_ret / ret_std, dtype=torch.float32, device=model.device)
                Xn = torch.clamp((X - obs_mean) / obs_std, -float(vec_norm.clip_obs), float(vec_norm.clip_obs))

                bc_epochs = int(tr.get("bc_epochs", 120))
                bc_lr = float(tr.get("bc_lr", 0.003))
                bc_bs = 256
                opt = torch.optim.Adam(model.policy.parameters(), lr=bc_lr)
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, bc_epochs), eta_min=bc_lr * 0.1)
                model.policy.set_training_mode(True)
                last_actor_mse = last_critic_mse = 0.0
                for _ in range(bc_epochs):
                    idx = torch.randperm(len(Xn), device=model.device)
                    for i in range(0, len(Xn), bc_bs):
                        b = idx[i : i + bc_bs]
                        pred_act = model.policy.get_distribution(Xn[b]).mode()
                        pred_val = model.policy.predict_values(Xn[b]).squeeze(-1)
                        actor_mse = ((pred_act - Y[b]) ** 2).mean()
                        critic_mse = ((pred_val - G[b]) ** 2).mean()
                        loss = actor_mse + 0.5 * critic_mse
                        opt.zero_grad()
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.policy.parameters(), 1.0)
                        opt.step()
                        last_actor_mse = float(actor_mse.item())
                        last_critic_mse = float(critic_mse.item())
                    sched.step()
                with torch.no_grad():
                    model.policy.log_std.data.fill_(float(tr.get("bc_init_log_std", -2.6)))
                print(
                    f"[bc] epochs={bc_epochs} eps={ok_eps} steps={len(d_obs)} "
                    f"actor_mse={last_actor_mse:.5f} critic_mse={last_critic_mse:.5f}",
                    flush=True,
                )

                X_all, Y_all = X, Y
                dagger_rounds = int(tr.get("dagger_rounds", 0))
                dagger_episodes = int(tr.get("dagger_episodes", 30))
                dagger_epochs = int(tr.get("dagger_epochs", 60))
                if dagger_rounds > 0 and dagger_episodes > 0:
                    d_env = PickPlaceEnv(config=cfg)
                    d_env.set_curriculum(1.0)
                    d_expert_fn, d_expert_init = demo_expert(d_env)
                    actor_params = list(model.policy.mlp_extractor.policy_net.parameters()) + list(
                        model.policy.action_net.parameters()
                    )
                    for r_idx in range(dagger_rounds):
                        new_obs, new_act = [], []
                        n_ok = 0
                        for ep_i in range(dagger_episodes):
                            o, _ = d_env.reset(seed=21000 + r_idx * 1000 + ep_i)
                            expert_state = d_expert_init()
                            done = False
                            ep_st = 0
                            info_d: dict = {}
                            while not done and ep_st < 280:
                                expert_a = d_expert_fn(d_env, expert_state)
                                new_obs.append(o.astype(np.float32))
                                new_act.append(np.clip(expert_a, -1.0, 1.0).astype(np.float32))
                                o_in = vec_norm.normalize_obs(o)
                                act_p, _ = model.predict(o_in, deterministic=True)
                                o, _, term, trunc, info_d = d_env.step(act_p)
                                done = term or trunc
                                ep_st += 1
                            n_ok += int(info_d.get("is_success", False))
                        X_new = torch.as_tensor(np.asarray(new_obs, dtype=np.float32), device=model.device)
                        Y_new = torch.as_tensor(np.asarray(new_act, dtype=np.float32), device=model.device)
                        X_all = torch.cat([X_all, X_new], dim=0)
                        Y_all = torch.cat([Y_all, Y_new], dim=0)
                        Xn_all = torch.clamp(
                            (X_all - obs_mean) / obs_std, -float(vec_norm.clip_obs), float(vec_norm.clip_obs)
                        )
                        opt_d = torch.optim.Adam(actor_params, lr=0.002)
                        sched_d = torch.optim.lr_scheduler.CosineAnnealingLR(
                            opt_d, T_max=max(1, dagger_epochs), eta_min=0.0002
                        )
                        model.policy.set_training_mode(True)
                        last_d_mse = 0.0
                        for _ in range(dagger_epochs):
                            idx_d = torch.randperm(len(Xn_all), device=model.device)
                            for i in range(0, len(Xn_all), bc_bs):
                                b = idx_d[i : i + bc_bs]
                                pred_act = model.policy.get_distribution(Xn_all[b]).mode()
                                d_loss = ((pred_act - Y_all[b]) ** 2).mean()
                                opt_d.zero_grad()
                                d_loss.backward()
                                torch.nn.utils.clip_grad_norm_(actor_params, 1.0)
                                opt_d.step()
                                last_d_mse = float(d_loss.item())
                            sched_d.step()
                        with torch.no_grad():
                            model.policy.log_std.data.fill_(float(tr.get("bc_init_log_std", -2.6)))
                        print(
                            f"[dagger r={r_idx + 1}] rollout_succ={n_ok}/{dagger_episodes} "
                            f"added={len(new_obs)} total={len(X_all)} actor_mse={last_d_mse:.5f}",
                            flush=True,
                        )
                    d_env.close()
                Xn_anchor = torch.clamp(
                    (X_all - obs_mean) / obs_std, -float(vec_norm.clip_obs), float(vec_norm.clip_obs)
                )
                model.set_bc_anchor(
                    Xn_anchor, Y_all,
                    coef_start=float(p.get("bc_anchor_start", 0.35)),
                    coef_end=float(p.get("bc_anchor_end", 0.05)),
                )
        model.adv_neg_scale = float(p.get("adv_neg_scale", 0.25))
        model.min_std = float(p.get("min_std", 0.03))
        model.max_std = float(p.get("max_std", 0.10))
    else:
        raise ValueError(f"unknown algorithm {algo}")

    if isinstance(model, StableSAC):
        model.min_ent_coef = float(tr.get("min_ent_coef", 0.005))
        model.max_ent_coef = float(tr.get("max_ent_coef", 0.20))
        model.max_grad_norm = float(tr.get("max_grad_norm", 10.0))

    cur = cfg["curriculum"]
    vf_warmup_iters = int(tr.get("vf_warmup_iters", 0)) if (algo == "ppo" and not args.resume and demo_episodes > 0) else 0
    bc_decay_frac = float(tr.get("bc_decay_frac", 0.0) or 0.0)
    servo_ramp_frac = cur.get("servo_ramp_frac")

    class CurriculumAndEval(BaseCallback):
        """커리큘럼 + Critic 워밍업 + 주기적 검증·최고 정책 저장."""

        def __init__(self) -> None:
            super().__init__()
            self.next_eval = int(tr["eval_every_steps"])
            self.last_eval_t = -1
            self.best_score = (-1.0, -1.0)
            self.t0 = time.time()
            self.n_rollouts = 0
            self.actor_frozen = False
            self.hist = run_dir / "eval_history.csv"
            with self.hist.open("w", newline="") as f:
                csv.writer(f).writerow(["timesteps", "curriculum", "success_rate", "mean_max_stage", "elapsed_s"])

        def _scale(self) -> float:
            if not cur["enabled"]:
                return 1.0
            frac = self.num_timesteps / max(1, steps * cur["full_at_fraction"])
            return float(min(1.0, cur["start_scale"] + (1 - cur["start_scale"]) * frac))

        def _demo_ratio(self) -> float:
            if demo_ratio <= 0.0 or demo_anneal_fraction <= 0.0:
                return 0.0
            frac = min(1.0, self.num_timesteps / max(1, steps * demo_anneal_fraction))
            return float(demo_ratio * (1.0 - frac))

        def set_actor_grad(self, enabled: bool) -> None:
            for mod in (self.model.policy.mlp_extractor.policy_net, self.model.policy.action_net):
                for p in mod.parameters():
                    p.requires_grad = enabled
            self.model.policy.log_std.requires_grad = enabled
            self.actor_frozen = not enabled

        def _save_policy(self, path: Path) -> None:
            if vec_norm is not None:
                save_folded_ppo(self.model, vec_norm, path, min_var=obs_min_var)
            else:
                self.model.save(str(path))

        def _run_eval_and_log(self, t_val: int) -> None:
            self.last_eval_t = int(t_val)
            r = quick_eval(self.model, cfg, int(tr["eval_episodes"]), seed=50000, vec_norm=vec_norm)
            with self.hist.open("a", newline="") as f:
                csv.writer(f).writerow([t_val, round(self._scale(), 3), r["success_rate"],
                                        r["mean_max_stage"], round(time.time() - self.t0)])
            print(f"[eval] t={t_val} curriculum={self._scale():.2f} "
                  f"success={r['success_rate']:.2f} stage={r['mean_max_stage']:.2f}", flush=True)
            score = (float(r["success_rate"]), float(r["mean_max_stage"]))
            if score > self.best_score or (score == self.best_score and t_val > 0):
                self.best_score = score
                self._save_policy(run_dir / "policy_best")

        def _bc_decay(self) -> None:
            """bc_decay_frac > 0: AnchoredPPO 의 선형식(end + (start-end)·progress)이 원하는 값을 내도록 start=end=coef."""
            if bc_decay_frac <= 0.0 or not hasattr(self.model, "bc_anchor_start"):
                return
            c = bc_decay_coef(self.num_timesteps, steps, float(tr.get("ppo", {}).get("bc_anchor_start", 0.35)), bc_decay_frac)
            self.model.bc_anchor_start = self.model.bc_anchor_end = c

        def _servo_ramp(self) -> None:
            if servo_ramp_frac:
                base_venv.env_method("set_servo_strength", servo_ramp_strength(self.num_timesteps, steps, servo_ramp_frac))

        def _on_training_start(self) -> None:
            self._servo_ramp()
            self._bc_decay()
            base_venv.env_method("set_curriculum", self._scale())
            rb = getattr(self.model, "replay_buffer", None)
            if rb is not None and hasattr(rb, "set_demo_ratio"):
                rb.set_demo_ratio(self._demo_ratio())
            self._run_eval_and_log(self.num_timesteps)

        def _on_rollout_end(self) -> None:
            if vf_warmup_iters > 0:
                if self.n_rollouts < vf_warmup_iters:
                    self.set_actor_grad(False)
                elif self.actor_frozen:
                    self.set_actor_grad(True)
                    print(f"[ppo] critic warmup done (iter={self.n_rollouts}), unfreezing actor", flush=True)
            self.n_rollouts += 1
            self._bc_decay()                 # 직후 model.train() 이 이 계수를 쓴다

        def _on_step(self) -> bool:
            if self.n_calls % 1000 == 0:
                self._servo_ramp()
                base_venv.env_method("set_curriculum", self._scale())
                rb = getattr(self.model, "replay_buffer", None)
                if rb is not None and hasattr(rb, "set_demo_ratio"):
                    rb.set_demo_ratio(self._demo_ratio())
            if self.num_timesteps >= self.next_eval:
                while self.num_timesteps >= self.next_eval:
                    self.next_eval += int(tr["eval_every_steps"])
                self._run_eval_and_log(self.num_timesteps)
            return True

    eval_cb = CurriculumAndEval()
    callbacks = CallbackList([
        eval_cb,
        CheckpointCallback(save_freq=max(1, int(tr["checkpoint_every_steps"]) // n_envs),
                           save_path=str(run_dir / "checkpoints"), name_prefix="ckpt"),
    ])
    t0 = time.time()
    try:
        model.learn(total_timesteps=steps, callback=callbacks, tb_log_name=algo,
                    reset_num_timesteps=not args.resume)
        if eval_cb.num_timesteps > eval_cb.last_eval_t:
            eval_cb._run_eval_and_log(eval_cb.num_timesteps)
    finally:
        if algo == "ppo" and eval_cb.actor_frozen:
            eval_cb.set_actor_grad(True)
        if vec_norm is not None:
            save_folded_ppo(model, vec_norm, run_dir / "policy_final", min_var=obs_min_var)
        else:
            model.save(str(run_dir / "policy_final"))
        (run_dir / "metrics.json").write_text(json.dumps({
            "run": args.run, "algorithm": algo, "steps": int(model.num_timesteps),
            "train_seconds": round(time.time() - t0, 1), "n_envs": n_envs, "seed": seed,
        }, indent=2, ensure_ascii=False), encoding="utf-8")
        (ROOT / "runs" / "latest_run.txt").write_text(args.run, encoding="utf-8")
        train_env.close()
        print(f"saved {run_dir / 'policy_final.zip'}")


if __name__ == "__main__":
    main()
