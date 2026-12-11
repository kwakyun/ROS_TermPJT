"""Offline grasp/release diagnosis with explicit recorded contracts; never initializes ROS."""
from __future__ import annotations
import argparse
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import numpy as np
import yaml
from pickplace.controller import PolicyCore
from pickplace.env import DEFAULT_MODEL, ROOT
from pickplace.evaluate import load_policy
from pickplace.kinematics import ArmKinematics, JOINT_NAMES
from real.policy_runner import RealRunnerAdapter, runner_ready_pose, select_runner_cfg

def flips(values):
    return int(np.count_nonzero(np.diff(np.asarray(values, dtype=int))))

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ("csv", "run-config", "real-config", "policy", "out"):
        ap.add_argument("--" + key, required=True)
    ap.add_argument("--adapter-source", help="Optional archived adapter source for a baseline replay")
    ap.add_argument("--baseline-json")
    ap.add_argument("--after", type=float, default=0.0)
    args = ap.parse_args()
    paths = {k: Path(getattr(args, k.replace("-", "_"))) for k in ("csv", "run-config", "real-config", "policy")}
    cfg = yaml.safe_load(paths["run-config"].read_text(encoding="utf-8"))
    rn = select_runner_cfg(yaml.safe_load(paths["real-config"].read_text(encoding="utf-8"))["runner"], cfg)
    adapter_type = RealRunnerAdapter
    if args.adapter_source:
        source = Path(args.adapter_source)
        spec = importlib.util.spec_from_file_location("archived_release_adapter", source)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        module.ROOT = ROOT
        adapter_type = module.RealRunnerAdapter
    else:
        source = Path(sys.modules[RealRunnerAdapter.__module__].__file__)
    paths["adapter"] = source
    c = cfg["control"]
    kin = ArmKinematics(DEFAULT_MODEL, iterations=c["ik_iterations"], damping=c["ik_damping"],
                        orientation_weight=c["ik_orientation_weight"])
    model = load_policy(paths["policy"], cfg["training"]["algorithm"])
    core = PolicyCore(cfg, kin, model)
    adapter = adapter_type(core, kin, runner_ready_pose(cfg, kin, rn), rn)
    rows = list(csv.DictReader(paths["csv"].open(encoding="utf-8")))
    if not rows or any(r.get("recovery_state", "POLICY") != "POLICY" for r in rows):
        raise ValueError("Requires a nonempty POLICY-only trial; recovery needs wrapper-state replay")
    records = []
    for row in rows:
        q = np.array([float(row["q_" + n]) for n in JOINT_NAMES])
        visible = int(row["cube_visible"])
        xy = np.array([float(row["cube_x"]), float(row["cube_y"])]) if visible else None
        yaw = float(row["cube_yaw"]) if visible else None
        cmd, target, action, info, meta = adapter.step(float(row["t"]), q, xy, yaw)
        records.append({"t": float(row["t"]), "q_gripper": float(q[-1]), "visible": bool(visible),
                        "action": action.tolist(), "q_cmd": cmd.tolist(), "grasped": bool(info["grasped_est"]),
                        "release": bool(meta["release_latched"]), "hold_open": bool(meta["hold_open"]),
                        "release_state": meta.get("release_state", "legacy"),
                        "policy_a_grip": meta.get("policy_a_grip"),
                        "open_confirmed": meta.get("release_open_confirmed"),
                        "est": np.asarray(info["cube_est"]).tolist()})
    after = [r for r in records if r["t"] >= args.after]
    logged_after = [r for r in rows if float(r["t"]) >= args.after]
    entered = next((r["t"] for r in records if r["release"]), None)
    active = [r for r in records if entered is not None and r["t"] >= entered]
    summary = {
        "rows": len(rows), "after_s": args.after, "release_enter_s": entered,
        "logged_sign_flips": flips([float(r["a_grip"]) > 0 for r in logged_after]),
        "replay_sign_flips": flips([r["action"][4] > 0 for r in after]),
        "logged_grasp_flips": flips([int(r["grasped_est"]) for r in logged_after]),
        "replay_grasp_flips": flips([r["grasped"] for r in after]),
        "close_commands_after_release": sum(r["action"][4] > 0 for r in active),
        "last_release_state": records[-1]["release_state"],
        "open_angle_grasp_rows": sum(r["grasped"] and r["q_gripper"] >= (adapter.open_hold_q or 0.40) for r in after),
    }
    if args.baseline_json:
        baseline = json.loads(Path(args.baseline_json).read_text(encoding="utf-8"))["records"]
        if len(baseline) != len(records):
            raise ValueError("Baseline row count mismatch")
        pairs = [(a, b) for a, b in zip(records, baseline) if entered is None or a["t"] < entered]
        summary["max_pre_release_command_diff_rad"] = max(float(np.max(np.abs(np.array(a["q_cmd"]) - b["q_cmd"]))) for a, b in pairs)
        summary["max_pre_release_action_diff"] = max(float(np.max(np.abs(np.array(a["action"]) - b["action"]))) for a, b in pairs)
    provenance = {k: {"file": p.name, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()} for k, p in paths.items()}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"summary": summary, "provenance": provenance, "records": records,
                               "limitation": "Open-loop replay holds recorded feedback fixed. Not a physical success or position prediction."}, indent=2), encoding="utf-8")
    print(json.dumps(summary), flush=True)

if __name__ == "__main__":
    main()
