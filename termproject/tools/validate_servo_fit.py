"""Validate fitted servo dynamics against recorded steps, without ROS or hardware."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from tools.servo_models import GravityModel, load_servo_fit, make_servo_model


def load_validation_segments(fit):
    from tools.servo_identify import LOG_DIR, ROOT, attach_gravity, load_step_log
    sources = fit.get("sources", {})
    segments = []
    for role in ("step", "refit"):
        for name in sources.get(role, []):
            if not Path(name).name.startswith("servo_step"):
                continue
            path = Path(name)
            if not path.is_absolute():
                path = LOG_DIR / path
            jetson = sources.get("refit_jetson") if role == "refit" else None
            if role == "refit" and not jetson:
                raise ValueError("Refit step validation requires saved sources.refit_jetson metadata")
            segments.extend(load_step_log(path, jetson=jetson))
    if not segments or not all(len(s.t) > 1 for s in segments):
        raise ValueError("No nonempty recorded step segments; an empty dataset cannot pass validation")
    attach_gravity(segments, GravityModel(ROOT / fit.get("gravity_model", "models/robot.xml")))
    return segments


def fitted_replay_metrics(fit, segments):
    from tools.servo_identify import metrics, model_from_params, replay_v2
    p = fit["models"][fit["adopted"]]["params"]
    params = {j: {"D": p["lag_s_by_joint"][j], "tau": p["resp_tau_s_by_joint"][j],
                  "lo": p["band_lo_rad"][j], "hi": p["band_hi_rad"][j],
                  "k": p["grav_k_rad_per_nm"][j]} for j in range(5)}
    totals = {}
    for s in segments:
        for model in (fit["adopted"], "day2"):
            sm, delay, tau = model_from_params(model, params)
            for name, result in metrics(s, replay_v2(s, sm, delay, tau)).items():
                item = totals.setdefault(name, {}).setdefault(model, {"sse": 0., "n": 0})
                item["sse"] += result["sse"]
                item["n"] += result["n"]
    for models in totals.values():
        for item in models.values():
            item["rmse_rad"] = float(np.sqrt(item["sse"] / item["n"]))
    return totals


def execution_replay(segment, fit_path, joint_delays):
    """Sample the actual model factory at recorded Jetson ticks; no MuJoCo plant."""
    hz = float(segment.jetson["control_hz"])
    dt = 1. / hz
    sm = make_servo_model("real_fit", call_hz=hz, fit_path=fit_path, joint_delays=joint_delays)
    sm.reset(segment.q[0])
    ramp = segment.r0.copy()
    limit = np.asarray(segment.jetson["max_vel_rad_s"]) * dt
    times = np.arange(int(np.ceil(segment.t[-1] / dt)) + 2) * dt
    states = [segment.q[0].copy()]
    for t in times[:-1]:
        index = np.searchsorted(segment.t, t + 1e-9, side="right") - 1
        target = segment.u[index] if index >= 0 else segment.r0
        ramp += np.clip(target - ramp, -limit, limit)
        gravity = segment.tau_g[max(0, index)] if segment.tau_g is not None else None
        states.append(sm.apply(ramp, step_lim=limit, tau_g=gravity))
    states = np.asarray(states)
    return np.column_stack([np.interp(segment.t, times, states[:, j]) for j in range(6)])


def main():
    from tools.servo_models import SERVO_FIT_PATH
    from tools.servo_identify import metrics
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fit", type=Path, default=SERVO_FIT_PATH)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    fit = load_servo_fit(args.fit)
    segments = load_validation_segments(fit)
    totals = fitted_replay_metrics(fit, segments)
    execution = {}
    for s in segments:
        for mode in ("legacy_shared", "per_joint"):
            pred = execution_replay(s, args.fit, mode == "per_joint")
            for name, result in metrics(s, pred).items():
                item = execution.setdefault(name, {}).setdefault(mode, {"n": 0, "sse": 0.})
                item["n"] += result["n"]
                item["sse"] += result["sse"]
    for modes in execution.values():
        for item in modes.values():
            item["rmse_mrad"] = 1000. * float(np.sqrt(item["sse"] / item["n"]))
    result = {"fit_sha256": hashlib.sha256(args.fit.read_bytes()).hexdigest(),
              "segments": [s.name for s in segments], "fitted_replay": totals,
              "factory_execution": execution,
              "limitation": "In-sample step replay checks model fidelity, not held-out generalization or robot task success."}
    reference = fit.get("step_rmse_rad", {}).get(fit["adopted"], {})
    comparisons = [abs(models[fit["adopted"]]["rmse_rad"] - reference[name]) < 2e-5
                   for name, models in totals.items() if name in reference]
    result["reference_metrics_checked"] = len(comparisons)
    result["reference_metrics_match"] = bool(comparisons and all(comparisons))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({"segments": len(segments), "factory_execution": execution}), flush=True)
    if not result["reference_metrics_match"]:
        raise SystemExit("Recorded reference RMSE was missing or not reproduced")


if __name__ == "__main__":
    main()
