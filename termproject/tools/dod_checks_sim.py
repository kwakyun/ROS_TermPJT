"""Simulation fault-matrix (13 conditions) and Trial 4 DoD gate checks."""
from __future__ import annotations

import os

# Prevent BLAS/Torch thread oversubscription in parent and spawned workers.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
import copy
import json
import math
import multiprocessing
import platform
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

TERMPROJECT_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = TERMPROJECT_ROOT.parent

if str(TERMPROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(TERMPROJECT_ROOT))

import tools.sim_faults as sf  # noqa: E402
from real.vision import load_homography  # noqa: E402
from tools.dod_checks_static import GateResult  # noqa: E402

CONDITIONS_13_ORDER: tuple[str, ...] = (
    "ideal_planA",
    "ideal_planA_parallax",
    "occ_real_noise03",
    "sag_n015",
    "sag_n025",
    "sag_n025_parallax",
    "sag_n045",
    "jetson_off",
    "jetson_off_parallax",
    "jetson_ti",
    "jetson_ti_parallax",
    "day1_planA",
    "day1_planA_par",
)

TRIAL4_START: tuple[float, float, float] = (0.2954, -0.0177, -0.7295)
DEFAULT_HOMOGRAPHY_PATH = TERMPROJECT_ROOT / "real" / "config" / "homography.yaml"

FAULT_13_THRESHOLDS: dict[str, int] = {
    "total": 80,
    "ideal_planA_parallax": 9,
    "sag_n025_parallax": 4,
    "day1_planA_par": 5,
}

_ORIG_REALISTIC_SIM_ROBOT = sf.RealisticSimRobot


def build_13_conditions(homography_path: Path | str | None = None) -> dict[str, dict[str, Any]]:
    """Return the exact ordered 13 fault-matrix condition specifications."""
    calib = load_homography(str(homography_path or DEFAULT_HOMOGRAPHY_PATH))
    specs: dict[str, dict[str, Any]] = {
        "ideal_planA": {"plan_a": True},
        "ideal_planA_parallax": {"plan_a": True, "lifted_parallax_calib": calib},
        "occ_real_noise03": {
            "plan_a": True,
            "occlusion": "real",
            "bias_max_m": None,
            "noise_xy_m": 0.0003,
        },
        "sag_n015": {"plan_a": True, "gravity_sag_rad": -0.015},
        "sag_n025": {"plan_a": True, "gravity_sag_rad": -0.025},
        "sag_n025_parallax": {
            "plan_a": True,
            "gravity_sag_rad": -0.025,
            "lifted_parallax_calib": calib,
        },
        "sag_n045": {"plan_a": True, "gravity_sag_rad": -0.045},
        "jetson_off": {"plan_a": True, "jetson": "joints_yaml"},
        "jetson_off_parallax": {
            "plan_a": True,
            "jetson": "joints_yaml",
            "lifted_parallax_calib": calib,
        },
        "jetson_ti": {
            "plan_a": True,
            "jetson": {"control_hz": 50.0, "publish_hz": 20.0, "tick_sync": "time_interp"},
        },
        "jetson_ti_parallax": {
            "plan_a": True,
            "jetson": {"control_hz": 50.0, "publish_hz": 20.0, "tick_sync": "time_interp"},
            "lifted_parallax_calib": calib,
        },
        "day1_planA": {**sf.PRESETS["day1_planA"], "plan_a": True},
        "day1_planA_par": {
            **sf.PRESETS["day1_planA"],
            "plan_a": True,
            "lifted_parallax_calib": calib,
        },
    }
    return {name: specs[name] for name in CONDITIONS_13_ORDER}


def configure_deterministic_runtime() -> None:
    """Pin BLAS/Torch threads and deterministic algorithms for repeatable simulation."""
    for env_key in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[env_key] = "1"
    try:
        import torch

        torch.set_num_threads(1)
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except Exception:
            pass
    except Exception:
        pass


def _worker_init() -> None:
    """Pin BLAS and PyTorch worker threads to 1 for deterministic multiprocessing."""
    configure_deterministic_runtime()


class _ObservingSimRobot(_ORIG_REALISTIC_SIM_ROBOT):
    """Passive RealisticSimRobot subclass that records contact, lift, and +X metrics."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.last_cube_dx_mm: float | None = None
        self.first_contact: bool = False
        self._first_contact_ended: bool = False
        self._saw_close_during_first_contact: bool = False
        self.first_lift_success: bool = False
        self.ever_lifted: bool = False

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        obs, info = super().reset(seed=seed, options=options)
        self.last_cube_dx_mm = None
        self.first_contact = False
        self._first_contact_ended = False
        self._saw_close_during_first_contact = False
        self.first_lift_success = False
        self.ever_lifted = False
        return obs, info

    def step_q(
        self,
        q_target: Sequence[float],
        grip_closed_cmd: bool,
        action_for_log: Any = None,
        is_raw: bool = False,
        adapter_grip_offset: float = 0.0,
    ):
        obs, reward, terminated, truncated, info = super().step_q(
            q_target,
            grip_closed_cmd,
            action_for_log=action_for_log,
            is_raw=is_raw,
            adapter_grip_offset=adapter_grip_offset,
        )
        self.last_cube_dx_mm = round(float((self.cube_pos()[0] - self.goal_xy[0]) * 1000.0), 3)
        self.ever_lifted = bool(self.tracker.ever_lifted)

        both = bool(info.get("both_fingers_contact", False))
        stage = int(info.get("stage", 0))
        if both and not self.first_contact and not self._first_contact_ended:
            self.first_contact = True
        if self.first_contact and not self._first_contact_ended and not self.first_lift_success:
            if grip_closed_cmd:
                self._saw_close_during_first_contact = True
            if stage >= 2:
                self.first_lift_success = True
            elif stage == 0 or (self._saw_close_during_first_contact and not grip_closed_cmd):
                self._first_contact_ended = True
        return obs, reward, terminated, truncated, info


def _run_episode_observed(
    task: tuple[str, dict[str, Any], int, str, str, tuple[float, float, float] | None, bool],
) -> tuple[str, dict[str, Any]]:
    cond_name, faults, seed, run, which, start, use_recovery = task
    orig_cls = sf.RealisticSimRobot
    captured: list[_ObservingSimRobot] = []

    class _ScopedObservingSimRobot(_ObservingSimRobot):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            captured.append(self)

    sf.RealisticSimRobot = _ScopedObservingSimRobot
    try:
        res = sf.run_episode(
            run=run,
            faults=faults,
            start=start,
            seed=int(seed),
            which=which,
            use_recovery=use_recovery,
        )
    finally:
        sf.RealisticSimRobot = orig_cls

    obs_robot = captured[-1] if captured else None
    row: dict[str, Any] = {
        "seed": int(res.get("seed", seed)),
        "success": bool(res.get("success", False)),
        "end_reason": str(res.get("end_reason", "")),
        "first_grasp_success": bool(res.get("first_grasp_success", False)),
        "first_contact": bool(obs_robot.first_contact) if obs_robot is not None else False,
        "first_lift_success": bool(obs_robot.first_lift_success) if obs_robot is not None else False,
        "ever_lifted": bool(obs_robot.ever_lifted) if obs_robot is not None else False,
        "final_margin_mm": float(res.get("final_margin_mm", 0.0)),
        "cube_final_dx_mm": obs_robot.last_cube_dx_mm if obs_robot is not None else None,
        "sim_time_s": float(res.get("sim_time_s", 0.0)),
        "max_stage": int(res.get("max_stage", 0)),
        "drops": int(res.get("drops", 0)),
        "recovery_count": int(res.get("recovery_count", 0)),
    }
    return cond_name, row


def _run_tasks(
    tasks: Sequence[tuple[str, dict[str, Any], int, str, str, tuple[float, float, float] | None, bool]],
    workers: int,
) -> list[tuple[str, dict[str, Any]]]:
    n_workers = max(1, int(workers))
    if n_workers > 1 and len(tasks) > 1:
        ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(
            max_workers=min(n_workers, len(tasks)),
            mp_context=ctx,
            initializer=_worker_init,
        ) as ex:
            return list(ex.map(_run_episode_observed, tasks))
    _worker_init()
    return [_run_episode_observed(t) for t in tasks]


def _extract_baseline_by_cond(baseline_data: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    data: Any = baseline_data
    if isinstance(data.get("fault_13"), dict):
        data = data["fault_13"]

    out: dict[str, list[dict[str, Any]]] = {}
    if isinstance(data.get("conditions"), dict):
        for cond, entry in data["conditions"].items():
            if isinstance(entry, list):
                out[str(cond)] = [dict(r) for r in entry]
            elif isinstance(entry, dict):
                for key in ("rows", "episodes", "seeds"):
                    if isinstance(entry.get(key), list):
                        out[str(cond)] = [dict(r) for r in entry[key]]
                        break
        return out

    if isinstance(data.get("results_by_cond"), dict):
        return {str(k): [dict(r) for r in v] for k, v in data["results_by_cond"].items() if isinstance(v, list)}

    return {
        str(k): [dict(r) for r in v]
        for k, v in data.items()
        if str(k) in CONDITIONS_13_ORDER and isinstance(v, list)
    }


def _compute_baseline_comparison(
    current_by_cond: dict[str, list[dict[str, Any]]],
    baseline_data: dict[str, Any],
) -> dict[str, Any]:
    base_by_cond = _extract_baseline_by_cond(baseline_data)
    regressions: list[dict[str, Any]] = []
    improvements: list[dict[str, Any]] = []
    common_pairs: list[tuple[float, float]] = []

    for cond in CONDITIONS_13_ORDER:
        base_rows = {int(r["seed"]): r for r in base_by_cond.get(cond, [])}
        cur_rows = {int(r["seed"]): r for r in current_by_cond.get(cond, [])}
        for seed in sorted(set(base_rows) & set(cur_rows)):
            b_row = base_rows[seed]
            c_row = cur_rows[seed]
            b_ok = bool(b_row.get("success", False))
            c_ok = bool(c_row.get("success", False))
            if b_ok and not c_ok:
                regressions.append(
                    {
                        "condition": cond,
                        "seed": int(seed),
                        "baseline_end_reason": str(b_row.get("end_reason", "")),
                        "current_end_reason": str(c_row.get("end_reason", "")),
                    }
                )
            elif (not b_ok) and c_ok:
                improvements.append(
                    {
                        "condition": cond,
                        "seed": int(seed),
                        "baseline_end_reason": str(b_row.get("end_reason", "")),
                        "current_end_reason": str(c_row.get("end_reason", "")),
                    }
                )
            elif b_ok and c_ok:
                b_dx = b_row.get("cube_final_dx_mm")
                c_dx = c_row.get("cube_final_dx_mm")
                if b_dx is not None and c_dx is not None:
                    bf = float(b_dx)
                    cf = float(c_dx)
                    if math.isfinite(bf) and math.isfinite(cf):
                        common_pairs.append((bf, cf))

    common_n = len(common_pairs)
    gt2_pairs = [(b, c) for b, c in common_pairs if b > 2.0]
    gt2_n = len(gt2_pairs)
    return {
        "regressions": regressions,
        "improvements": improvements,
        "n_regressions": len(regressions),
        "n_improvements": len(improvements),
        "common_n": common_n,
        "baseline_mean_dx_mm": round(sum(b for b, _ in common_pairs) / common_n, 3) if common_n else None,
        "current_mean_dx_mm": round(sum(c for _, c in common_pairs) / common_n, 3) if common_n else None,
        "delta_mean_dx_mm": round(sum(c - b for b, c in common_pairs) / common_n, 3) if common_n else None,
        "gt2_n": gt2_n,
        "gt2_baseline_mean_dx_mm": round(sum(b for b, _ in gt2_pairs) / gt2_n, 3) if gt2_n else None,
        "gt2_current_mean_dx_mm": round(sum(c for _, c in gt2_pairs) / gt2_n, 3) if gt2_n else None,
        "gt2_delta_mean_dx_mm": round(sum(c - b for b, c in gt2_pairs) / gt2_n, 3) if gt2_n else None,
    }


def evaluate_fault_13_results(
    results_by_cond: dict[str, list[dict[str, Any]]],
    baseline_data: dict[str, Any] | None = None,
    strict_no_regression: bool = False,
) -> tuple[GateResult, dict[str, Any]]:
    """Evaluate 13-condition fault-matrix results against hard DoD thresholds and optional baseline."""
    counts: dict[str, int] = {}
    conditions_detail: dict[str, dict[str, Any]] = {}
    normalized_by_cond: dict[str, list[dict[str, Any]]] = {}
    total_success = 0
    total_episodes = 0

    for cond in CONDITIONS_13_ORDER:
        rows = sorted(
            (dict(r) for r in results_by_cond.get(cond, [])),
            key=lambda r: int(r.get("seed", 0)),
        )
        succ = sum(1 for r in rows if bool(r.get("success", False)))
        n_rows = len(rows)
        counts[cond] = succ
        total_success += succ
        total_episodes += n_rows
        normalized_by_cond[cond] = rows
        conditions_detail[cond] = {
            "success": succ,
            "n": n_rows,
            "rows": rows,
        }

    thresholds: dict[str, Any] = {
        **FAULT_13_THRESHOLDS,
        "strict_no_regression": bool(strict_no_regression),
    }
    passed = (
        total_success >= FAULT_13_THRESHOLDS["total"]
        and counts["ideal_planA_parallax"] >= FAULT_13_THRESHOLDS["ideal_planA_parallax"]
        and counts["sag_n025_parallax"] >= FAULT_13_THRESHOLDS["sag_n025_parallax"]
        and counts["day1_planA_par"] >= FAULT_13_THRESHOLDS["day1_planA_par"]
    )

    baseline_cmp: dict[str, Any] | None = None
    if baseline_data is not None:
        baseline_cmp = _compute_baseline_comparison(normalized_by_cond, baseline_data)
        if strict_no_regression and baseline_cmp["n_regressions"] > 0:
            passed = False

    actual: dict[str, Any] = {
        "total_success": total_success,
        "total_episodes": total_episodes,
        "counts": counts,
        "ideal_planA_parallax": counts["ideal_planA_parallax"],
        "sag_n025_parallax": counts["sag_n025_parallax"],
        "day1_planA_par": counts["day1_planA_par"],
    }
    if baseline_cmp is not None:
        actual["n_regressions"] = baseline_cmp["n_regressions"]
        actual["n_improvements"] = baseline_cmp["n_improvements"]

    detail = (
        f"{total_success}/{total_episodes} "
        f"(ideal_planA_parallax={counts['ideal_planA_parallax']}/{conditions_detail['ideal_planA_parallax']['n']}, "
        f"sag_n025_parallax={counts['sag_n025_parallax']}/{conditions_detail['sag_n025_parallax']['n']}, "
        f"day1_planA_par={counts['day1_planA_par']}/{conditions_detail['day1_planA_par']['n']})"
    )
    if baseline_cmp is not None:
        detail += (
            f", regressions={baseline_cmp['n_regressions']}, "
            f"improvements={baseline_cmp['n_improvements']}"
        )

    details: dict[str, Any] = {
        "total_success": total_success,
        "total_episodes": total_episodes,
        "counts": counts,
        "conditions": conditions_detail,
        "thresholds": thresholds,
        "baseline_comparison": baseline_cmp,
        "regressions": list(baseline_cmp["regressions"]) if baseline_cmp is not None else [],
        "improvements": list(baseline_cmp["improvements"]) if baseline_cmp is not None else [],
    }
    return GateResult("G_FAULT_13", passed, actual, thresholds, detail), details


def evaluate_trial4_results(
    seed_rows: list[dict[str, Any]],
    min_lift: int = 0,
    min_success: int = 2,
) -> tuple[GateResult, dict[str, Any]]:
    """Evaluate Trial 4 diagonal-pose simulation replay results."""
    rows = sorted((dict(r) for r in seed_rows), key=lambda r: int(r.get("seed", 0)))
    n_episodes = len(rows)
    first_contact = sum(1 for r in rows if bool(r.get("first_contact", False)))
    first_lift = sum(1 for r in rows if bool(r.get("first_lift_success", False)))
    ever_lifted = sum(1 for r in rows if bool(r.get("ever_lifted", False)))
    final_success = sum(1 for r in rows if bool(r.get("success", False)))

    passed = first_lift >= int(min_lift) and final_success >= int(min_success)
    actual: dict[str, Any] = {
        "n_episodes": n_episodes,
        "first_contact": first_contact,
        "first_lift": first_lift,
        "ever_lifted": ever_lifted,
        "final_success": final_success,
    }
    threshold = {"min_lift": int(min_lift), "min_success": int(min_success)}
    detail = (
        f"trial4 {final_success}/{n_episodes} success "
        f"(first_contact={first_contact}/{n_episodes}, "
        f"first_lift={first_lift}/{n_episodes}, "
        f"ever_lifted={ever_lifted}/{n_episodes})"
    )
    details: dict[str, Any] = {
        "condition": "day1_planA_par",
        "start": list(TRIAL4_START),
        "n_episodes": n_episodes,
        "first_contact": first_contact,
        "first_lift": first_lift,
        "ever_lifted": ever_lifted,
        "final_success": final_success,
        "rows": rows,
    }
    return GateResult("G_TRIAL4", passed, actual, threshold, detail), details


def run_fault_13_gate(
    baseline_path: Path | str | None = None,
    strict_no_regression: bool = False,
    workers: int = 6,
    run: str = "A_front_p25_h1",
    which: str = "final",
    seeds: Sequence[int] = tuple(range(10)),
    homography_path: Path | str | None = None,
) -> tuple[GateResult, dict[str, Any]]:
    """Execute the 13-condition simulation fault matrix and evaluate DoD thresholds."""
    cond_specs = build_13_conditions(homography_path=homography_path)
    seed_list = [int(s) for s in seeds]
    tasks = [
        (cond_name, cond_specs[cond_name], seed, run, which, None, True)
        for cond_name in CONDITIONS_13_ORDER
        for seed in seed_list
    ]
    outputs = _run_tasks(tasks, workers=workers)
    by_cond: dict[str, list[dict[str, Any]]] = {cond: [] for cond in CONDITIONS_13_ORDER}
    for cond_name, row in outputs:
        by_cond[cond_name].append(row)

    baseline_data = load_baseline_snapshot(baseline_path) if baseline_path is not None else None
    gate, details = evaluate_fault_13_results(
        by_cond,
        baseline_data=baseline_data,
        strict_no_regression=strict_no_regression,
    )
    details["run"] = run
    details["which"] = which
    return gate, details


def run_trial4_gate(
    min_lift: int = 0,
    min_success: int = 2,
    workers: int = 6,
    run: str = "A_front_p25_h1",
    which: str = "final",
    seeds: Sequence[int] = tuple(range(10)),
    homography_path: Path | str | None = None,
) -> tuple[GateResult, dict[str, Any]]:
    """Execute Trial 4 diagonal-pose simulation episodes and evaluate DoD gate."""
    day1_par_faults = build_13_conditions(homography_path=homography_path)["day1_planA_par"]
    tasks = [
        ("day1_planA_par", day1_par_faults, int(seed), run, which, TRIAL4_START, True)
        for seed in seeds
    ]
    outputs = _run_tasks(tasks, workers=workers)
    seed_rows = [row for _, row in outputs]
    gate, details = evaluate_trial4_results(
        seed_rows,
        min_lift=min_lift,
        min_success=min_success,
    )
    details["run"] = run
    details["which"] = which
    return gate, details


def _git_rev(short: bool) -> str:
    args = ["git", "-C", str(REPO_ROOT), "rev-parse"]
    if short:
        args.append("--short")
    args.append("HEAD")
    try:
        proc = subprocess.run(args, capture_output=True, text=True, check=False)
        if proc.returncode == 0:
            return proc.stdout.strip()
    except Exception:
        pass
    return ""


def _cpu_model_name() -> str:
    cpuinfo = Path("/proc/cpuinfo")
    try:
        if cpuinfo.is_file():
            for line in cpuinfo.read_text(encoding="utf-8", errors="replace").splitlines():
                if line.lower().startswith("model name") and ":" in line:
                    return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or platform.machine() or "unknown"


def _pkg_version(module_name: str) -> str:
    try:
        mod = __import__(module_name)
        return str(getattr(mod, "__version__", "unknown"))
    except Exception:
        return "unavailable"


def _collect_env_meta() -> dict[str, Any]:
    return {
        "python_version": platform.python_version(),
        "platform": f"{platform.system()} {platform.release()}".strip(),
        "machine": platform.machine(),
        "cpu_model": _cpu_model_name(),
        "torch_version": _pkg_version("torch"),
        "mujoco_version": _pkg_version("mujoco"),
        "numpy_version": _pkg_version("numpy"),
        "stable_baselines3_version": _pkg_version("stable_baselines3"),
    }


def save_baseline_snapshot(
    path: Path | str,
    fault13_details: dict[str, Any],
    trial4_details: dict[str, Any] | None = None,
    run: str = "A_front_p25_h1",
    which: str = "final",
) -> Path:
    """Save 13-condition and optional Trial 4 baseline snapshot JSON without personal paths."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": 1,
        "git_head": _git_rev(short=False),
        "git_short": _git_rev(short=True),
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "run": str(run),
        "which": str(which),
        "env_meta": _collect_env_meta(),
        "fault_13": copy.deepcopy(fault13_details),
        "trial_4": copy.deepcopy(trial4_details) if trial4_details is not None else None,
    }
    out_path.write_text(json.dumps(payload, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    return out_path


def load_baseline_snapshot(path: Path | str) -> dict[str, Any]:
    """Load a previously saved baseline snapshot JSON file."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in baseline snapshot: {path}")
    return data


def _main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run simulation DoD gates (13-cond fault matrix & Trial 4).")
    ap.add_argument("--fault13", action="store_true", help="Run 13-condition fault matrix gate.")
    ap.add_argument("--trial4", action="store_true", help="Run Trial 4 gate.")
    ap.add_argument("--baseline", type=str, default=None, help="Optional baseline snapshot JSON path.")
    ap.add_argument("--save-baseline", type=str, default=None, help="Optional output snapshot JSON path.")
    ap.add_argument("--strict-no-regression", action="store_true")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--run", type=str, default="A_front_p25_h1")
    ap.add_argument("--which", type=str, default="final", choices=["best", "final"])
    ap.add_argument("--min-lift", type=int, default=0)
    ap.add_argument("--min-success", type=int, default=2)
    args = ap.parse_args(argv)

    run_f13 = args.fault13 or (not args.fault13 and not args.trial4)
    run_t4 = args.trial4 or (not args.fault13 and not args.trial4)

    all_passed = True
    f13_details: dict[str, Any] | None = None
    t4_details: dict[str, Any] | None = None

    if run_f13:
        g13, f13_details = run_fault_13_gate(
            baseline_path=args.baseline,
            strict_no_regression=args.strict_no_regression,
            workers=args.workers,
            run=args.run,
            which=args.which,
        )
        print(f"[{g13.name}] {'PASS' if g13.passed else 'FAIL'}: {g13.detail}")
        all_passed = all_passed and g13.passed

    if run_t4:
        gt4, t4_details = run_trial4_gate(
            min_lift=args.min_lift,
            min_success=args.min_success,
            workers=args.workers,
            run=args.run,
            which=args.which,
        )
        print(f"[{gt4.name}] {'PASS' if gt4.passed else 'FAIL'}: {gt4.detail}")
        all_passed = all_passed and gt4.passed

    if args.save_baseline and f13_details is not None:
        saved = save_baseline_snapshot(
            args.save_baseline,
            f13_details,
            trial4_details=t4_details,
            run=args.run,
            which=args.which,
        )
        print(f"Saved baseline snapshot: {saved}")

    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(_main())
