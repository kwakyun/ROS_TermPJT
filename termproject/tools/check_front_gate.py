"""Front-tilt policy pre-deployment gate check.

Verifies that a trained policy does not over-rely on small wrist_roll or
gripper open-boost perturbations and reproduces safe downward approach on
real trial 1 row 0 before real-robot deployment.

Usage:
    python -m tools.check_front_gate --run A_front_p25n [--which best|final]
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pickplace.controller import PolicyCore, ready_pose  # noqa: E402
from pickplace.env import scene_path  # noqa: E402
from pickplace.evaluate import load_policy  # noqa: E402
from pickplace.kinematics import (GRIPPER_INDEX, JOINT_NAMES, ROLL_INDEX,  # noqa: E402
                                  ArmKinematics)

TRIAL1_CSV = ROOT / "logs" / "real" / "20261211_193817_trial1.csv"
WEIGHT_NORM_LIMIT = 120.0
DZ_THRESHOLD = -0.10
ROLL_OFFSETS = (-0.04, -0.03, -0.02, -0.01, 0.0, 0.011, 0.02, 0.03, 0.04)
ROLL_ACTIVE_LIMIT = 0.03
ROLL_DIFF_LIMIT = 0.25
GRIP_SWEEP = (0.55, 0.57, 0.59, 0.605, 0.62)
GRIP_REF = 0.55
GRIP_DIFF_LIMIT = 0.20


def _col_l2_norm(weight, col: int) -> float:
    return float(weight[:, col].detach().cpu().norm(2).item())


def _predict_at(core: PolicyCore, model, q: np.ndarray,
                cxy: np.ndarray, cyaw: float) -> np.ndarray:
    core.reset()
    obs = core.observe(q, cxy, cyaw)
    a, _ = model.predict(obs, deterministic=True)
    return np.asarray(a, dtype=float).reshape(5)


def _load_trial1_row0(csv_path: Path = TRIAL1_CSV) -> tuple[np.ndarray, np.ndarray, float]:
    with csv_path.open("r", newline="", encoding="utf-8") as f:
        row = next(csv.DictReader(f))
    q0 = np.array([float(row[f"q_{n}"]) for n in JOINT_NAMES], dtype=float)
    cxy = np.array([float(row["cube_x"]), float(row["cube_y"])], dtype=float)
    cyaw = float(row["cube_yaw"])
    return q0, cxy, cyaw


def _gate1_weight_norm(model) -> bool:
    mlp = model.policy.mlp_extractor
    w_pi = mlp.policy_net[0].weight
    w_vf = mlp.value_net[0].weight
    pi_col4 = _col_l2_norm(w_pi, 4)
    pi_col10 = _col_l2_norm(w_pi, 10)
    vf_col4 = _col_l2_norm(w_vf, 4)
    vf_col10 = _col_l2_norm(w_vf, 10)
    passed = pi_col4 < WEIGHT_NORM_LIMIT and vf_col4 < WEIGHT_NORM_LIMIT
    status = "PASS" if passed else "FAIL"
    print(f"[Gate 1] Weight norm: {status}")
    print(f"  policy_net[0].weight L2 col4 (wrist_roll) = {pi_col4:.4f}, col10 (cos2gyaw) = {pi_col10:.4f}")
    print(f"  value_net[0].weight  L2 col4 (wrist_roll) = {vf_col4:.4f}, col10 (cos2gyaw) = {vf_col10:.4f}")
    print(f"  criterion: pi_col4 < {WEIGHT_NORM_LIMIT:.1f} and vf_col4 < {WEIGHT_NORM_LIMIT:.1f}")
    return passed


def _gate2_trial1_replay(core: PolicyCore, model, q0: np.ndarray,
                         cxy: np.ndarray, cyaw: float) -> bool:
    a = _predict_at(core, model, q0, cxy, cyaw)
    passed = float(a[2]) < DZ_THRESHOLD and float(a[4]) < 0.0
    status = "PASS" if passed else "FAIL"
    print(f"[Gate 2] Real trial 1 row-0 replay: {status}")
    print(f"  a = [dx={a[0]:+.4f}, dy={a[1]:+.4f}, dz={a[2]:+.4f}, dyaw={a[3]:+.4f}, grip={a[4]:+.4f}]")
    print(f"  criterion: a[2] < {DZ_THRESHOLD:.2f} and a[4] < 0.00")
    return passed


def _run_sweep(core: PolicyCore, model, q_ready: np.ndarray, idx: int,
               values: tuple[float, ...], cxy: np.ndarray, cyaw: float,
               relative: bool, ref_value: float) -> list[tuple[float, float, np.ndarray, float]]:
    entries: list[tuple[float, float, np.ndarray]] = []
    a_ref: np.ndarray | None = None
    for val in values:
        q = q_ready.copy()
        q[idx] = q[idx] + val if relative else val
        a = _predict_at(core, model, q, cxy, cyaw)
        entries.append((val, float(q[idx]), a))
        if abs(val - ref_value) < 1e-12:
            a_ref = a
    if a_ref is None:
        raise RuntimeError(f"Reference value {ref_value} not found in sweep")
    return [(val, q_val, a, float(np.max(np.abs(a - a_ref)))) for val, q_val, a in entries]


def _gate3_roll_sweep(core: PolicyCore, model, q_ready: np.ndarray,
                      cxy: np.ndarray, cyaw: float) -> bool:
    rows = _run_sweep(
        core, model, q_ready, ROLL_INDEX, ROLL_OFFSETS, cxy, cyaw,
        relative=True, ref_value=0.0,
    )
    active = [r for r in rows if abs(r[0]) <= ROLL_ACTIVE_LIMIT + 1e-9]
    dz_ok = all(float(a[2]) < DZ_THRESHOLD for _, _, a, _ in active)
    max_inf_diff = max(diff for _, _, _, diff in active)
    passed = dz_ok and max_inf_diff < ROLL_DIFF_LIMIT
    status = "PASS" if passed else "FAIL"
    print(f"[Gate 3] wrist_roll offset sweep: {status}")
    print("     off      roll     a_dx     a_dy     a_dz   a_grip  ||a-a_ref||_inf")
    for off, roll, a, diff in rows:
        print(f"  {off:+6.3f}  {roll:+8.4f}  {a[0]:+7.4f}  {a[1]:+7.4f}  {a[2]:+7.4f}  {a[4]:+7.4f}  {diff:14.4f}")
    print(f"  within |off| <= {ROLL_ACTIVE_LIMIT:.2f}: all a_dz < {DZ_THRESHOLD:.2f} -> {dz_ok}, "
          f"max_inf_diff = {max_inf_diff:.4f} (limit < {ROLL_DIFF_LIMIT:.2f})")
    return passed


def _gate4_grip_sweep(core: PolicyCore, model, q_ready: np.ndarray,
                      cxy: np.ndarray, cyaw: float) -> bool:
    rows = _run_sweep(
        core, model, q_ready, GRIPPER_INDEX, GRIP_SWEEP, cxy, cyaw,
        relative=False, ref_value=GRIP_REF,
    )
    dz_ok = all(float(a[2]) < DZ_THRESHOLD for _, _, a, _ in rows)
    max_inf_diff = max(diff for _, _, _, diff in rows)
    passed = dz_ok and max_inf_diff < GRIP_DIFF_LIMIT
    status = "PASS" if passed else "FAIL"
    print(f"[Gate 4] q_grip open-boost sweep: {status}")
    print("  q_grip     a_dx     a_dy     a_dz   a_grip  ||a-a_ref||_inf")
    for g, _, a, diff in rows:
        print(f"  {g:6.3f}  {a[0]:+7.4f}  {a[1]:+7.4f}  {a[2]:+7.4f}  {a[4]:+7.4f}  {diff:14.4f}")
    print(f"  all a_dz < {DZ_THRESHOLD:.2f} -> {dz_ok}, "
          f"max_inf_diff = {max_inf_diff:.4f} (limit < {GRIP_DIFF_LIMIT:.2f})")
    return passed


def run_gates(run: str, which: str = "best") -> bool:
    run_dir = ROOT / "runs" / run
    cfg = yaml.safe_load((run_dir / "run_config.yaml").read_text(encoding="utf-8"))
    policy_path = run_dir / f"policy_{which}.zip"
    model = load_policy(policy_path, cfg["training"]["algorithm"])

    c = cfg["control"]
    kin = ArmKinematics(
        model_path=scene_path(cfg),
        iterations=c["ik_iterations"],
        damping=c["ik_damping"],
        orientation_weight=c["ik_orientation_weight"],
    )
    core = PolicyCore(cfg, kin, model)
    q_ready = ready_pose(cfg, kin)
    q0, cxy, cyaw = _load_trial1_row0()

    print(f"Checking run={run} ({policy_path.name}, approach={c.get('approach', 'down')})")
    g1 = _gate1_weight_norm(model)
    g2 = _gate2_trial1_replay(core, model, q0, cxy, cyaw)
    g3 = _gate3_roll_sweep(core, model, q_ready, cxy, cyaw)
    g4 = _gate4_grip_sweep(core, model, q_ready, cxy, cyaw)

    all_pass = g1 and g2 and g3 and g4
    print("ALL GATES PASS" if all_pass else "GATE FAILED")
    return all_pass


def main() -> None:
    ap = argparse.ArgumentParser(description="Pre-deployment front-tilt gate check.")
    ap.add_argument("--run", required=True, help="Run directory name under runs/")
    ap.add_argument("--which", default="best", choices=["best", "final"],
                    help="Policy checkpoint to verify (default: best)")
    args = ap.parse_args()
    ok = run_gates(args.run, args.which)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
