"""W5 불감대 관문 (b) 원인 분리: 러너 경로 1회차를 스텝별로 기록한다.

tools.sim_faults.run_episode 와 같은 순서(측정 → 카메라 → runner.step → policy_to_raw_q → step_q)를 밟고,
스텝마다 단계(stage)·큐브 높이·trim·관절 오차(명령 − 측정)·정책 행동을 csv 로 남긴다.

  python reports/runner_front/diag_deadband.py --run A_front_v1_r1:final --preset raw+chc+trim+freeze --seeds 0 1 2
"""
from __future__ import annotations

import argparse
import copy
import csv
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import tools.sim_faults as sf  # noqa: E402
from pickplace.controller import PolicyCore  # noqa: E402
from pickplace.kinematics import GRIPPER_INDEX  # noqa: E402
from reports.jitter_fix.eval_faults import SUITES, preset_cfg  # noqa: E402

STAGES = ["approach", "grasped", "lifted", "placed", "released", "success"]


def run(run_name: str, which: str, preset: str, seed: int, suite: str, out_dir: Path | None,
        adapter_extra: dict | None = None) -> dict:
    RealRunnerAdapter = sf._import_real_adapter()
    from policy_runner import runner_ready_pose  # noqa: E402
    from real.recovery import RecoveryWrapper  # noqa: E402
    cfg, model = sf.load_run_bundle(run_name, which)
    f = copy.deepcopy(sf.PRESETS["ideal"])
    f.update(SUITES[suite]["faults"])
    servo, gripper, camera = sf.build_fault_components(f)
    over = preset_cfg(preset)
    if adapter_extra:
        over = dict(over or {}, **adapter_extra)
    rn = sf.build_adapter_cfg(f, over, run_cfg=cfg)
    robot = sf.RealisticSimRobot(config=cfg, servo=servo, gripper=gripper, camera=camera)
    robot.reset(seed=seed)
    q_ready = runner_ready_pose(cfg, robot.kin, rn)
    core = PolicyCore(cfg, robot.kin, model)
    adapter = RealRunnerAdapter(core, robot.kin, q_ready, rn)
    runner = RecoveryWrapper(adapter, rn)
    runner.reset()
    rng = np.random.default_rng(int(seed) + 10007)
    rows = []
    info = robot._info(False, False, "running")
    for _ in range(robot.max_steps):
        t = float(robot.data.time)
        q = robot.joint_measure()
        q_raw = q.copy()
        q_raw[GRIPPER_INDEX] += adapter.grip_off
        q_pol = adapter.raw_to_policy_q(q_raw)
        gp = robot.kin.fk(q_pol)["grasp_point"]
        cxy, cyaw = camera.measure(robot.cube_pos()[:2], robot.cube_yaw(), gp, rng=rng)
        q_cmd, q_tgt, act, sinfo, meta = runner.step(t, q_pol, cxy, cyaw)
        q_cmd_raw = adapter.policy_to_raw_q(q_cmd, q_meas_pol=q_pol)
        _, _, term, trunc, info = robot.step_q(q_cmd_raw, grip_closed_cmd=bool(act[4] > 0.0), action_for_log=act,
                                               is_raw=True, adapter_grip_offset=adapter.grip_off)
        cp = robot.cube_pos()
        rows.append({
            "t": round(t, 2), "stage": int(info["stage"]), "cube_z_mm": round((cp[2] - robot.rest_z) * 1000, 2),
            "gp_x": round(gp[0], 4), "gp_y": round(gp[1], 4), "gp_z": round(gp[2], 4),
            "cube_x": round(cp[0], 4), "cube_y": round(cp[1], 4),
            "q_grip": round(float(q_pol[GRIPPER_INDEX]), 3),
            **{f"a{i}": round(float(act[i]), 3) for i in range(5)},
            **{f"err{j}": round(float(q_cmd[j] - q_pol[j]), 4) for j in range(5)},
            **{f"dtgt{j}": round(float(q_tgt[j] - q_pol[j]), 4) for j in range(5)},
            **{f"trim{j}": round(float(meta["q_trim"][j]), 4) for j in range(5)},
            "hold": int(meta.get("hold_close", False)), "frozen": int(meta.get("vision_frozen", False)),
            "rec": meta.get("recovery_state", "POLICY"), "contact": int(info.get("both_fingers_contact", False)),
            "obs": " ".join(f"{v:.4f}" for v in np.asarray(sinfo.get("obs", []), dtype=float)),
        })
        if term or trunc:
            break
    robot.close()
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        tag = f"{run_name}_{which}_{preset.replace('+', 'p')}_{suite}_s{seed}"
        with (out_dir / f"diag_{tag}.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    st = np.array([r["stage"] for r in rows])
    t_stage = {STAGES[s]: next((r["t"] for r in rows if r["stage"] >= s), None) for s in range(1, 6)}
    # 단계별 체류 시간과 그 단계의 평균 |관절 목표 증분| (불감대 정체 판단)
    dwell = {STAGES[s]: round(float((st == s).sum()) * robot.dt, 2) for s in range(0, 5)}
    approach_rows = [r for r in rows if r["stage"] == 0 and r["hold"] == 0]
    dt_mean = (np.mean([[abs(r[f"dtgt{j}"]) for j in range(4)] for r in approach_rows], axis=0).round(4).tolist()
               if approach_rows else None)
    return {"seed": seed, "end": str(info["end_reason"]), "t_stage": t_stage, "dwell": dwell,
            "approach_mean_abs_dtgt": dt_mean, "drops": int(info["drops"]),
            "max_trim": [round(max(abs(r[f"trim{j}"]) for r in rows), 3) for j in range(5)]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="A_front_v1_r1:final")
    ap.add_argument("--preset", default="raw+chc+trim+freeze")
    ap.add_argument("--suite", default="joint_db_day2")
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    ap.add_argument("--extra", nargs="*", default=[], help="key=value 어댑터 추가 오버라이드")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "diag"))
    ap.add_argument("--no-csv", action="store_true")
    a = ap.parse_args()
    import yaml
    extra = {k: yaml.safe_load(v) for k, v in (x.split("=", 1) for x in a.extra)}
    rn, wh = a.run.split(":")
    res = []
    for s in a.seeds:
        r = run(rn, wh, a.preset, s, a.suite, None if a.no_csv else Path(a.out), extra or None)
        res.append(r)
        print(r, flush=True)
    print("SUMMARY", a.preset, a.extra, a.suite, dict(Counter(r["end"] for r in res)))


if __name__ == "__main__":
    main()
