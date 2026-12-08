"""[진단 W1b] env.step 경로와 sim_faults 러너 경로(RAW 보정 off, ideal)를 같은 seed 로 나란히 진행하며
틱마다 관측(obs)·관절 목표·물리 상태를 비교해 처음 어긋나는 틱과 원인 항목을 찾는다.

mode lockstep : 두 경로를 각자 닫힌 루프로 돌리며 obs/q 차이 기록 (실제 성공률 격차의 원인)
mode open     : env 가 진행하고 같은 입력(env q, env 카메라 측정)을 어댑터에 넣어 어댑터 자체 차이만 본다

  python reports/runner_parity/trace_parity.py --run A_sym_horiz_p90 --which final --seed 0
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pickplace.controller import PolicyCore  # noqa: E402
from pickplace.env import PickPlaceEnv  # noqa: E402
from pickplace.kinematics import GRIPPER_INDEX  # noqa: E402
from tools.sim_faults import (PRESETS, RealisticSimRobot, _import_real_adapter, build_adapter_cfg,  # noqa: E402
                              build_fault_components, load_run_bundle)


from tools.sim_faults import ADAPTER_ALL_OFF as TRUE_RAW  # noqa: E402  (V7 놓기 키까지 끈 단일 정의)


def make_runner(cfg, model, adapter_over=None):
    RealRunnerAdapter = _import_real_adapter()
    from policy_runner import runner_ready_pose  # noqa: E402
    servo, gripper, camera = build_fault_components(PRESETS["ideal"])
    rn = build_adapter_cfg({"plan_a": True}, dict(TRUE_RAW, **(adapter_over or {})))
    robot = RealisticSimRobot(config=cfg, servo=servo, gripper=gripper, camera=camera)
    core = PolicyCore(cfg, robot.kin, model)
    ad = RealRunnerAdapter(core, robot.kin, runner_ready_pose(cfg, robot.kin, rn), rn)
    return robot, camera, core, ad


def lockstep(run, which, seed, steps, adapter_over=None, verbose=True):
    cfg, model = load_run_bundle(run, which)
    env = PickPlaceEnv(config=cfg)
    robot, camera, core, ad = make_runner(cfg, model, adapter_over)
    obs_e, _ = env.reset(seed=seed)
    robot.reset(seed=seed)
    ad.reset()
    rng = np.random.default_rng(seed + 10007)
    first = None
    out = []
    for k in range(steps):
        # --- 러너 경로 (sim_faults.run_episode 와 같은 순서)
        t = float(robot.data.time)
        q_m = robot.joint_measure()
        q_raw_in = q_m.copy(); q_raw_in[GRIPPER_INDEX] += ad.grip_off
        q_pol = ad.raw_to_policy_q(q_raw_in)
        gp = robot.kin.fk(q_pol)["grasp_point"]
        cxy, cyaw = camera.measure(robot.cube_pos()[:2], robot.cube_yaw(), gp, rng=rng)
        q_cmd, q_tgt, a_r, info_r, meta = ad.step(t, q_pol, cxy, cyaw)
        obs_r = info_r["obs"]
        q_cmd_raw = ad.policy_to_raw_q(q_cmd, q_meas_pol=q_pol)
        # --- env 경로
        a_e, _ = model.predict(obs_e, deterministic=True)
        q_tgt_e, _ = env.action_to_joint_target(np.asarray(a_e, float), env.joint_q())
        d_obs = np.abs(obs_r - obs_e)
        d_q = float(np.max(np.abs(env.joint_q() - robot.joint_q())))
        cmd_eff = q_cmd_raw.copy(); cmd_eff[GRIPPER_INDEX] -= ad.grip_off
        rec = dict(k=k, t=round(t, 3), obs_max=float(d_obs.max()), obs_idx=int(d_obs.argmax()),
                   q_phys=d_q, a_max=float(np.max(np.abs(np.asarray(a_r) - a_e))),
                   tgt_vs_cmd=float(np.max(np.abs(cmd_eff - q_tgt))),
                   tgt_vs_cmd_idx=int(np.argmax(np.abs(cmd_eff - q_tgt))),
                   step_e=env.steps, step_r=core.steps - 1)
        out.append(rec)
        if first is None and (rec["obs_max"] > 1e-6 or rec["q_phys"] > 1e-9):
            first = rec
            if verbose:
                print("FIRST DIVERGENCE", rec)
                print("  obs_env", np.round(obs_e, 5))
                print("  obs_run", np.round(obs_r, 5))
                print("  idx>1e-6", np.where(d_obs > 1e-6)[0])
        if verbose and rec["tgt_vs_cmd"] > 1e-9 and k < 400 and (k % 20 == 0):
            print("  cmd!=tgt", rec)
        obs_e, _, te, tr, ie = env.step(a_e)
        _, _, te2, tr2, ir = robot.step_q(q_cmd_raw, grip_closed_cmd=bool(a_r[4] > 0), action_for_log=a_r,
                                          is_raw=True, adapter_grip_offset=ad.grip_off)
        if te or tr or te2 or tr2:
            break
    if verbose:
        print("env end", ie["end_reason"], "runner end", ir["end_reason"], "steps", k + 1)
    return first, out, ie, ir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="A_sym_horiz_p90"); ap.add_argument("--which", default="final")
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--steps", type=int, default=600)
    a = ap.parse_args()
    lockstep(a.run, a.which, a.seed, a.steps)


if __name__ == "__main__":
    main()
