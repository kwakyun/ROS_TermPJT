"""Static, contract, hygiene, real-trial, and submission-archive DoD gate checks."""
from __future__ import annotations

import copy
import csv
import dataclasses
import math
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import yaml

TERMPROJECT_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = TERMPROJECT_ROOT.parent

if str(TERMPROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(TERMPROJECT_ROOT))

from pickplace.env import PickPlaceEnv, deep_update  # noqa: E402
from pickplace.evaluate import load_policy, run_episode  # noqa: E402
from pickplace.observation import est_goal_margin  # noqa: E402
from real.policy_runner import CSV_HEADER, select_runner_cfg  # noqa: E402
from real.vision_yolo import YoloCubeDetector  # noqa: E402
from tools.make_r1_configs import BLOCKS  # noqa: E402

EXPECTED_CSV_HEADER: list[str] = [
    "t",
    "q_shoulder_pan",
    "q_shoulder_lift",
    "q_elbow_flex",
    "q_wrist_flex",
    "q_wrist_roll",
    "q_gripper",
    "cube_visible",
    "cube_x",
    "cube_y",
    "cube_yaw",
    "est_x",
    "est_y",
    "est_z",
    "grasped_est",
    "a_dx",
    "a_dy",
    "a_dz",
    "a_dyaw",
    "a_grip",
    "tgt_shoulder_pan",
    "tgt_shoulder_lift",
    "tgt_elbow_flex",
    "tgt_wrist_flex",
    "tgt_wrist_roll",
    "tgt_gripper",
    "ik_error",
    "vision_frozen",
    "hold_close",
    "trim_lift",
    "trim_elbow",
    "trim_pan",
    "trim_wflex",
    "trim_wroll",
    "recovery_state",
    "recovery_count",
    "approach_guard",
    "recovery_reason",
    "grasp_obs_remap",
    "grasp_hold_clamp",
    "grasp_obs_recenter",
    "policy_a_grip",
    "release_latched",
    "hold_open",
    "release_state",
    "release_open_confirmed",
]

FROZEN_REPO_PATHS: tuple[str, ...] = (
    "termproject/runs/A_front_p25_h1/policy_final.zip",
    "termproject/real/models/cube_obb.pt",
    "termproject/real/config/homography.yaml",
    "termproject/jetson_ws",
)

REQUIRED_ARCHIVE_FILES: tuple[str, ...] = (
    "requirements.txt",
    "README.md",
    "config/task.yaml",
    "config/exp_A_front_v2_eval_nominal.yaml",
    "models/pickplace_scene_bracket.xml",
    "models/robot_bracket.xml",
    "runs/A_front_p25_h1/policy_final.zip",
    "runs/A_front_p25_h1/run_config.yaml",
    "real/models/cube_obb.pt",
    "real/config/real.yaml",
    "real/config/homography.yaml",
    "real/policy_runner.py",
    "real/cube_detector.py",
    "pickplace/env.py",
    "pickplace/evaluate.py",
    "pickplace/record_video.py",
    "pickplace/geometry.py",
    "pickplace/kinematics.py",
    "pickplace/controller.py",
    "pickplace/observation.py",
    "pickplace/reward.py",
)

OFFICIAL_TASK_CONSTANTS: dict[str, Any] = {
    "cube_half_size_m": 0.0125,
    "spawn_x": [0.270, 0.330],
    "spawn_y": [-0.060, 0.060],
    "goal_center_xy": [0.390, 0.000],
    "goal_half_size_m": 0.025,
    "time_limit_s": 30.0,
    "hold_time_s": 2.0,
    "lift_clearance_m": 0.002,
}

_FORBIDDEN_DETECTOR_KEYS = (
    "hsv_ranges",
    "min_area_px",
    "max_aspect_ratio",
    "min_fill_ratio",
)
_FORBIDDEN_RUNTIME_HSV_TOKENS = (
    "detect_cube_hsv",
    "color_mask",
    "hsv_ranges",
    "inRange",
    "findContours",
)
_SELFTEST_MODULES = (
    "tools.calibrate_fk_offset",
    "tools.lab_occlusion_map",
    "tools.servo_step_test",
    "tools.gripper_timing",
)

_AGENT_DIR_PREFIX = "ag" + "ent/"
_HOME_PREFIX = "/ho" + "me/"
_WIN_USERS_CLASS = "[" + chr(92) * 2 + "/]"
_DOUBLE_OPEN_BRACE = chr(123) * 2
_DOUBLE_CLOSE_BRACE = chr(125) * 2

_HOME_USER_RE = re.compile(_HOME_PREFIX + r"[A-Za-z0-9_.-]+")
_HOME_PREFIX_RE = re.compile(_HOME_PREFIX)
_WIN_USERS_RE = re.compile("C:" + _WIN_USERS_CLASS + "Users", re.IGNORECASE)
_AGENT_REF_RE = re.compile(r"(?<![A-Za-z0-9_])" + _AGENT_DIR_PREFIX)
_BRACE_DOC_RE = re.compile(re.escape(_DOUBLE_OPEN_BRACE) + "|" + re.escape(_DOUBLE_CLOSE_BRACE))
_BRACE_PY_RE = re.compile(
    re.escape(_DOUBLE_OPEN_BRACE) + r"[A-Za-z0-9_.-]+" + re.escape(_DOUBLE_CLOSE_BRACE)
)
_WIN_GITDIR_RE = re.compile(r"^gitdir:\s*[A-Za-z]:[\\/]")
_WSL_MNT_RE = re.compile(r"^/mnt/([a-zA-Z])(?:/(.*))?$")

_DOC_BRACE_EXTS = {".md", ".yaml", ".yml", ".txt", ".json"}
_TEXT_SCAN_EXTS = {".py", ".md", ".yaml", ".yml", ".txt", ".json", ".sh", ".cfg", ".ini", ".toml"}
_ARCHIVE_TEXT_EXTS = {".py", ".md", ".yaml", ".yml", ".txt", ".sh", ".json"}

_FORBIDDEN_ARCHIVE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("logs/yolo/", re.compile(r"(^|/)logs/yolo(/|$)")),
    ("runs/.*/checkpoints/", re.compile(r"(^|/)runs/.*/checkpoints(/|$)")),
    ("reserved_dir", re.compile(r"(^|/)" + "ag" + r"ent(/|$)")),
    (".env", re.compile(r"(^|/)\.env")),
    ("__pycache__/", re.compile(r"(^|/)__pycache__(/|$)")),
    (".pyc", re.compile(r"\.pyc$")),
    (".git", re.compile(r"(^|/)\.git(/|$)")),
)


@dataclass
class GateResult:
    """Structured result emitted by a DoD gate check."""

    name: str
    passed: bool
    actual: Any
    threshold: Any
    detail: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize this gate result to a plain dictionary."""
        return dataclasses.asdict(self)


def _single_thread_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    env = os.environ.copy()
    env.update(
        {
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "NUMEXPR_NUM_THREADS": "1",
            "PYTHONUNBUFFERED": "1",
            "PYTHONPATH": str(TERMPROJECT_ROOT),
        }
    )
    if extra:
        env.update(extra)
    return env


def _is_float_close(val: Any, expected: float, tol: float = 1e-9) -> bool:
    if isinstance(val, bool) or val is None:
        return False
    try:
        num = float(val)
    except (TypeError, ValueError):
        return False
    return math.isfinite(num) and math.isclose(num, expected, rel_tol=0.0, abs_tol=tol)


def _is_exact_int(val: Any, expected: int) -> bool:
    if isinstance(val, bool) or val is None:
        return False
    try:
        return int(val) == expected and float(val) == float(expected)
    except (TypeError, ValueError):
        return False


def _to_windows_path(path: Path) -> str | None:
    """Convert a POSIX/WSL path to a Windows path when running under WSL."""
    wslpath = shutil.which("wslpath")
    if wslpath:
        proc = subprocess.run(
            [wslpath, "-w", str(path)],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        out = proc.stdout.strip()
        if proc.returncode == 0 and out:
            return out
    m = _WSL_MNT_RE.match(str(path))
    if m:
        drive = m.group(1).upper()
        rest = (m.group(2) or "").replace("/", "\\")
        return f"{drive}:\\{rest}" if rest else f"{drive}:\\"
    return None


def _resolve_git_invocation(root: Path) -> tuple[str, str, list[str]]:
    """Select git binary and root path, falling back to git.exe for Windows worktrees in WSL."""
    dot_git = root / ".git"
    if os.name == "posix" and dot_git.is_file():
        try:
            first_line = dot_git.read_text(encoding="utf-8", errors="replace").splitlines()[0].strip()
        except (IndexError, OSError):
            first_line = ""
        if _WIN_GITDIR_RE.match(first_line) and shutil.which("git.exe"):
            win_root = _to_windows_path(root)
            if win_root is not None:
                return ("git.exe", win_root, ["-c", "core.longpaths=true"])
    return ("git", str(root), [])


def _run_git(root: Path, git_args: Sequence[str]) -> subprocess.CompletedProcess[str]:
    """Run git in root with stdin detached and UTF-8 decoding."""
    git_exe, git_root, extra_args = _resolve_git_invocation(root)
    cmd = [git_exe, "-C", git_root, *extra_args, *git_args]
    return subprocess.run(
        cmd,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )


def _load_yaml_dict(path: Path) -> dict[str, Any]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"YAML root must be a mapping: {path}")
    return data


def _resolve_model_path(model_spec: str, real_yaml_path: Path | None) -> Path:
    p = Path(model_spec)
    if p.is_absolute():
        return p
    cand_tp = TERMPROJECT_ROOT / p
    if cand_tp.exists():
        return cand_tp
    if real_yaml_path is not None:
        cand_rel = real_yaml_path.resolve().parent / p
        if cand_rel.exists():
            return cand_rel
    return cand_tp


def _check_float_pair(val: Any, expected: Sequence[float], label: str, failures: list[str]) -> None:
    if not isinstance(val, (list, tuple)) or len(val) != len(expected):
        failures.append(f"{label}={val!r} != {list(expected)}")
        return
    for idx, (a, e) in enumerate(zip(val, expected)):
        if not _is_float_close(a, float(e)):
            failures.append(f"{label}[{idx}]={a!r} != {e}")


def check_spec_compliance(
    real_yaml_path: Path | str | None = None,
    runs_dir: Path | str | None = None,
    load_yolo: bool = True,
    cube_detector_path: Path | str | None = None,
    task_yaml_path: Path | str | None = None,
    config_dir: Path | str | None = None,
    gate_name: str = "G_SPEC_COMPLIANCE",
) -> GateResult:
    """Verify official task specification, 65-deg front_tilt contract, and YOLO-only vision compliance."""
    name = gate_name
    threshold = {
        "run": "A_front_p25_h1",
        "which": "final",
        "approach": "front_tilt",
        "front_pitch_deg": 25.0,
        "front_branch": 1,
        "front_phi_max_deg": 0.0,
        "grasp_min_z_m": 0.0,
        "approach_guard_z_m": 0.0,
        "grasp_roll_offset_rad": 0.0,
        "grasp_roll_window_rad": 0.0,
        "detector_conf_range": [0.35, 0.75],
        "detector_model_suffix": "cube_obb.pt",
        "task_constants": OFFICIAL_TASK_CONSTANTS,
        "load_yolo": load_yolo,
    }
    ry_path = Path(real_yaml_path) if real_yaml_path is not None else TERMPROJECT_ROOT / "real/config/real.yaml"
    r_dir = Path(runs_dir) if runs_dir is not None else TERMPROJECT_ROOT / "runs"
    det_py = (
        Path(cube_detector_path) if cube_detector_path is not None else TERMPROJECT_ROOT / "real/cube_detector.py"
    )
    failures: list[str] = []
    actual: dict[str, Any] = {"real_yaml": str(ry_path), "runs_dir": str(r_dir)}

    t_path: Path | None = None
    if task_yaml_path is not None:
        t_path = Path(task_yaml_path)
    elif real_yaml_path is None:
        t_path = TERMPROJECT_ROOT / "config/task.yaml"
    if t_path is not None:
        actual["task_yaml"] = str(t_path)
        if not t_path.is_file():
            failures.append(f"missing task.yaml: {t_path}")
        else:
            try:
                task_doc = _load_yaml_dict(t_path)
                task_sec = task_doc.get("task")
                if not isinstance(task_sec, dict):
                    failures.append("missing task mapping in task.yaml")
                else:
                    actual["task"] = {
                        "cube_half_size_m": task_sec.get("cube_half_size_m"),
                        "spawn": task_sec.get("spawn"),
                        "goal": task_sec.get("goal"),
                        "time_limit_s": task_sec.get("time_limit_s"),
                        "hold_time_s": task_sec.get("hold_time_s"),
                        "lift_clearance_m": task_sec.get("lift_clearance_m"),
                    }
                    for key in ("cube_half_size_m", "time_limit_s", "hold_time_s", "lift_clearance_m"):
                        if not _is_float_close(task_sec.get(key), float(OFFICIAL_TASK_CONSTANTS[key])):
                            failures.append(f"task.{key}={task_sec.get(key)!r} != {OFFICIAL_TASK_CONSTANTS[key]}")
                    spawn = task_sec.get("spawn") or {}
                    _check_float_pair(spawn.get("x"), OFFICIAL_TASK_CONSTANTS["spawn_x"], "task.spawn.x", failures)
                    _check_float_pair(spawn.get("y"), OFFICIAL_TASK_CONSTANTS["spawn_y"], "task.spawn.y", failures)
                    goal = task_sec.get("goal") or {}
                    _check_float_pair(
                        goal.get("center_xy"), OFFICIAL_TASK_CONSTANTS["goal_center_xy"], "task.goal.center_xy", failures
                    )
                    if not _is_float_close(goal.get("half_size_m"), float(OFFICIAL_TASK_CONSTANTS["goal_half_size_m"])):
                        failures.append(
                            f"task.goal.half_size_m={goal.get('half_size_m')!r} != {OFFICIAL_TASK_CONSTANTS['goal_half_size_m']}"
                        )
            except Exception as exc:
                failures.append(f"failed to load task.yaml: {exc}")

    try:
        real_cfg = _load_yaml_dict(ry_path)
    except Exception as exc:
        return GateResult(name, False, actual, threshold, f"failed to load real.yaml: {exc}")

    runner_raw = real_cfg.get("runner")
    det_cfg = real_cfg.get("detector")
    if not isinstance(runner_raw, dict):
        return GateResult(name, False, actual, threshold, "missing runner mapping in real.yaml")
    if not isinstance(det_cfg, dict):
        return GateResult(name, False, actual, threshold, "missing detector mapping in real.yaml")

    run_name = runner_raw.get("run")
    which = runner_raw.get("which")
    actual["run"] = run_name
    actual["which"] = which
    if run_name != "A_front_p25_h1":
        failures.append(f"runner.run={run_name!r} != 'A_front_p25_h1'")
    if which != "final":
        failures.append(f"runner.which={which!r} != 'final'")

    run_dir = r_dir / str(run_name or "")
    policy_path = run_dir / f"policy_{which}.zip"
    run_cfg_path = run_dir / "run_config.yaml"
    actual["policy_exists"] = policy_path.is_file()
    if not policy_path.is_file():
        failures.append(f"missing policy archive: {policy_path}")

    run_cfg: dict[str, Any] | None = None
    if not run_cfg_path.is_file():
        failures.append(f"missing run_config.yaml: {run_cfg_path}")
    else:
        try:
            run_cfg = _load_yaml_dict(run_cfg_path)
        except Exception as exc:
            failures.append(f"failed to load run_config.yaml: {exc}")

    if run_cfg is not None:
        algo = (run_cfg.get("training") or {}).get("algorithm")
        if algo not in ("ppo", "sac"):
            failures.append(f"training.algorithm={algo!r} not in ('ppo', 'sac')")
        ctrl = run_cfg.get("control")
        if not isinstance(ctrl, dict):
            failures.append("missing control mapping in run_config.yaml")
        else:
            actual["control"] = {
                "approach": ctrl.get("approach"),
                "front_pitch_deg": ctrl.get("front_pitch_deg"),
                "front_branch": ctrl.get("front_branch"),
                "front_phi_max_deg": ctrl.get("front_phi_max_deg"),
            }
            if ctrl.get("approach") != "front_tilt":
                failures.append(f"control.approach={ctrl.get('approach')!r} != 'front_tilt'")
            if not _is_float_close(ctrl.get("front_pitch_deg"), 25.0):
                failures.append(f"control.front_pitch_deg={ctrl.get('front_pitch_deg')!r} != 25.0")
            if not _is_exact_int(ctrl.get("front_branch"), 1):
                failures.append(f"control.front_branch={ctrl.get('front_branch')!r} != 1")
            if not _is_float_close(ctrl.get("front_phi_max_deg"), 0.0):
                failures.append(f"control.front_phi_max_deg={ctrl.get('front_phi_max_deg')!r} != 0.0")

            eff = select_runner_cfg(runner_raw, run_cfg)
            float_checks = (
                ("grasp_min_z_m", 0.0),
                ("approach_guard_z_m", 0.0),
                ("grasp_roll_offset_rad", 0.0),
                ("grasp_roll_window_rad", 0.0),
            )
            eff_summary: dict[str, Any] = {}
            for key, exp_val in float_checks:
                val = eff.get(key)
                eff_summary[key] = val
                if not _is_float_close(val, exp_val):
                    failures.append(f"effective runner.{key}={val!r} != {exp_val}")
            # Record internal tuning parameters for observability without hard-blocking tuning changes.
            for key in (
                "grasp_jaw_contact_offset_m",
                "trim_mode",
                "carry_max_z_m",
                "carry_parallax_correction",
                "post_release_slew_rad",
                "post_place_auto_ready",
            ):
                eff_summary[key] = eff.get(key)
            actual["effective_runner"] = eff_summary

    model_spec = str(det_cfg.get("model", ""))
    model_path = _resolve_model_path(model_spec, ry_path if real_yaml_path is not None else None)
    actual["detector_model"] = model_spec
    actual["detector_model_exists"] = model_path.is_file()
    if not model_spec.endswith("cube_obb.pt"):
        failures.append(f"detector.model={model_spec!r} does not end with 'cube_obb.pt'")
    if not model_path.is_file():
        failures.append(f"detector model not found: {model_path}")

    conf_val = det_cfg.get("conf", -1)
    actual["detector_conf"] = conf_val
    if isinstance(conf_val, bool):
        failures.append("detector.conf must be numeric, got bool")
    else:
        try:
            conf_f = float(conf_val)
            if not (0.35 <= conf_f <= 0.75):
                failures.append(f"detector.conf={conf_f} outside [0.35, 0.75]")
        except (TypeError, ValueError):
            failures.append(f"detector.conf invalid: {conf_val!r}")

    bad_det_keys = [k for k in _FORBIDDEN_DETECTOR_KEYS if k in det_cfg]
    if bad_det_keys:
        failures.append(f"forbidden top-level detector keys: {bad_det_keys}")

    if not det_py.is_file():
        failures.append(f"missing cube_detector.py: {det_py}")
    else:
        det_src = det_py.read_text(encoding="utf-8", errors="replace")
        bad_tokens = [tok for tok in _FORBIDDEN_RUNTIME_HSV_TOKENS if tok in det_src]
        actual["cube_detector_forbidden_tokens"] = bad_tokens
        if bad_tokens:
            failures.append(f"forbidden HSV tokens in {det_py.name}: {bad_tokens}")

    cfg_dir_path: Path | None = None
    if config_dir is not None:
        cfg_dir_path = Path(config_dir)
    elif real_yaml_path is None:
        cfg_dir_path = TERMPROJECT_ROOT / "real/config"
    if cfg_dir_path is not None:
        cal_status: dict[str, bool] = {}
        for cal_name in ("homography.yaml", "occlusion_model.yaml", "servo_fit.yaml"):
            ok_cal = (cfg_dir_path / cal_name).is_file()
            cal_status[cal_name] = ok_cal
            if not ok_cal:
                failures.append(f"missing calibration file: {cfg_dir_path / cal_name}")
        actual["calibration_files"] = cal_status

    if load_yolo:
        if not model_path.is_file():
            actual["yolo_loaded"] = False
        else:
            det_copy = dict(det_cfg)
            det_copy["model"] = str(model_path)
            try:
                YoloCubeDetector(det_copy)
                actual["yolo_loaded"] = True
            except Exception as exc:
                actual["yolo_loaded"] = False
                failures.append(f"YoloCubeDetector failed: {type(exc).__name__}: {exc}")

    passed = len(failures) == 0
    detail = "spec compliance verified" if passed else "; ".join(failures)
    return GateResult(name=name, passed=passed, actual=actual, threshold=threshold, detail=detail)


def check_contract(
    real_yaml_path: Path | str | None = None,
    runs_dir: Path | str | None = None,
    load_yolo: bool = True,
    cube_detector_path: Path | str | None = None,
    task_yaml_path: Path | str | None = None,
    config_dir: Path | str | None = None,
) -> GateResult:
    """Verify frozen policy, runner, detector, and YOLO contract consistency."""
    return check_spec_compliance(
        real_yaml_path=real_yaml_path,
        runs_dir=runs_dir,
        load_yolo=load_yolo,
        cube_detector_path=cube_detector_path,
        task_yaml_path=task_yaml_path,
        config_dir=config_dir,
        gate_name="G_CONTRACT",
    )


def _describe_dict_diff(expected: Any, actual: Any, prefix: str = "") -> list[str]:
    diffs: list[str] = []
    if type(expected) is not type(actual) or not isinstance(expected, dict):
        if expected != actual:
            diffs.append(f"{prefix or '<root>'}: expected={expected!r}, actual={actual!r}")
        return diffs
    for key in sorted(set(expected) | set(actual)):
        sub = f"{prefix}.{key}" if prefix else str(key)
        if key not in expected:
            diffs.append(f"{sub}: unexpected key")
        elif key not in actual:
            diffs.append(f"{sub}: missing key")
        else:
            diffs.extend(_describe_dict_diff(expected[key], actual[key], sub))
    return diffs


def check_r1_sync(
    real_yaml_path: Path | str | None = None,
    r1_dir: Path | str | None = None,
) -> GateResult:
    """Verify r1/{r1a,r1b,r1c}.yaml match real.yaml plus tools.make_r1_configs.BLOCKS."""
    name = "G_R1_SYNC"
    ry_path = Path(real_yaml_path) if real_yaml_path is not None else TERMPROJECT_ROOT / "real/config/real.yaml"
    out_dir = Path(r1_dir) if r1_dir is not None else TERMPROJECT_ROOT / "real/config/r1"
    threshold = sorted(BLOCKS.keys())

    try:
        base = _load_yaml_dict(ry_path)
    except Exception as exc:
        return GateResult(name, False, {}, threshold, f"failed to load real.yaml: {exc}")
    if not isinstance(base.get("runner"), dict):
        return GateResult(name, False, {}, threshold, "missing runner mapping in real.yaml")

    failures: list[str] = []
    matched: list[str] = []
    for cfg_name, over in BLOCKS.items():
        expected = copy.deepcopy(base)
        expected["runner"].update(copy.deepcopy(over))
        target = out_dir / f"{cfg_name}.yaml"
        if not target.is_file():
            failures.append(f"missing {target}")
            continue
        try:
            actual_cfg = _load_yaml_dict(target)
        except Exception as exc:
            failures.append(f"failed to parse {target}: {exc}")
            continue
        if actual_cfg == expected:
            matched.append(cfg_name)
        else:
            diffs = _describe_dict_diff(expected, actual_cfg)
            preview = ", ".join(diffs[:5]) + ("..." if len(diffs) > 5 else "")
            failures.append(f"{cfg_name}.yaml drift: {preview}")

    passed = len(failures) == 0
    detail = f"all {len(matched)} r1 configs in sync" if passed else "; ".join(failures)
    return GateResult(name=name, passed=passed, actual=matched, threshold=threshold, detail=detail)


def check_csv_schema(header: Sequence[str] | None = None) -> GateResult:
    """Verify real trial CSV header has the exact 46 expected columns."""
    name = "G_CSV_SCHEMA"
    hdr = list(CSV_HEADER if header is None else header)
    matches = len(hdr) == 46 and hdr == EXPECTED_CSV_HEADER
    detail = "46-column schema exact match" if matches else (
        f"header mismatch: len={len(hdr)} (expected 46)"
    )
    if not matches and len(hdr) == len(EXPECTED_CSV_HEADER):
        bad = [
            f"col{idx}:{a!r}!={e!r}"
            for idx, (a, e) in enumerate(zip(hdr, EXPECTED_CSV_HEADER))
            if a != e
        ]
        detail = "; ".join(bad[:5]) + ("..." if len(bad) > 5 else "")
    return GateResult(
        name=name,
        passed=matches,
        actual={"length": len(hdr), "exact_match": matches},
        threshold={"length": 46, "columns": EXPECTED_CSV_HEADER},
        detail=detail,
    )


def check_frozen_files(
    baseline_ref: str = "HEAD",
    repo_root: Path | str | None = None,
) -> GateResult:
    """Verify frozen checkpoints, model weights, homography, and jetson_ws are unchanged."""
    name = "G_FROZEN"
    root = Path(repo_root) if repo_root is not None else REPO_ROOT
    failures: list[str] = []
    status_map: dict[str, str] = {}

    for rel in FROZEN_REPO_PATHS:
        target = root / rel
        if not target.exists():
            status_map[rel] = "missing"
            failures.append(f"missing frozen path: {rel}")
            continue
        diff_proc = _run_git(
            root,
            ["-c", "core.autocrlf=true", "diff", "--quiet", baseline_ref, "--", rel],
        )
        if diff_proc.returncode == 0:
            status_map[rel] = "clean"
        elif diff_proc.returncode == 1:
            status_map[rel] = "modified"
            failures.append(f"modified vs {baseline_ref}: {rel}")
        else:
            status_map[rel] = f"git_err({diff_proc.returncode})"
            err_msg = (diff_proc.stderr or diff_proc.stdout).strip()
            failures.append(f"git diff failed for {rel}: {err_msg or diff_proc.returncode}")

    jetson_rel = "termproject/jetson_ws"
    if (root / jetson_rel).exists():
        st_proc = _run_git(
            root,
            [
                "-c",
                "core.autocrlf=true",
                "-c",
                "core.quotePath=false",
                "status",
                "--porcelain",
                "--",
                jetson_rel,
            ],
        )
        if st_proc.returncode != 0:
            err_msg = (st_proc.stderr or st_proc.stdout).strip()
            failures.append(f"git status failed for {jetson_rel}: {err_msg or st_proc.returncode}")
        elif st_proc.stdout.strip():
            lines = [ln for ln in st_proc.stdout.splitlines() if ln.strip()]
            status_map[jetson_rel] = "dirty"
            failures.append(f"untracked/dirty entries in {jetson_rel}: {lines[:5]}")

    passed = len(failures) == 0
    detail = "all frozen paths clean" if passed else "; ".join(failures)
    return GateResult(
        name=name,
        passed=passed,
        actual=status_map,
        threshold={"baseline_ref": baseline_ref, "paths": list(FROZEN_REPO_PATHS)},
        detail=detail,
    )


def check_parity_and_front_gate(
    run: str = "A_front_p25_h1",
    which: str = "final",
    python_exe: str | None = None,
) -> GateResult:
    """Run tools.check_runner_parity and tools.check_front_gate subprocesses."""
    name = "G_PARITY_FRONT"
    py = python_exe or sys.executable
    env = _single_thread_env()
    parity_cmd = [py, "-m", "tools.check_runner_parity", "--run", run, "--which", which]
    front_cmd = [py, "-m", "tools.check_front_gate", "--run", run, "--which", which]

    parity_proc = subprocess.run(parity_cmd, cwd=TERMPROJECT_ROOT, env=env, capture_output=True, text=True, check=False)
    front_proc = subprocess.run(front_cmd, cwd=TERMPROJECT_ROOT, env=env, capture_output=True, text=True, check=False)

    parity_ok = parity_proc.returncode == 0 and "PARITY OK" in parity_proc.stdout
    front_ok = front_proc.returncode == 0 and "ALL GATES PASS" in front_proc.stdout

    failures: list[str] = []
    if not parity_ok:
        failures.append(
            f"parity rc={parity_proc.returncode} (PARITY OK={'PARITY OK' in parity_proc.stdout})"
        )
    if not front_ok:
        failures.append(
            f"front_gate rc={front_proc.returncode} (ALL GATES PASS={'ALL GATES PASS' in front_proc.stdout})"
        )

    passed = parity_ok and front_ok
    actual = {
        "parity_rc": parity_proc.returncode,
        "parity_ok": parity_ok,
        "front_rc": front_proc.returncode,
        "front_ok": front_ok,
    }
    threshold = {"run": run, "which": which, "parity": "PARITY OK", "front_gate": "ALL GATES PASS"}
    detail = "parity and front gate passed" if passed else "; ".join(failures)
    return GateResult(name=name, passed=passed, actual=actual, threshold=threshold, detail=detail)


def check_unit_and_selftests(
    include_verify_dod_test: bool | None = None,
    python_exe: str | None = None,
) -> GateResult:
    """Discover and run tests/test_*.py and the 4 tool selftests."""
    name = "G_TESTS"
    py = python_exe or sys.executable
    env = _single_thread_env({"VERIFY_DOD_NO_RECURSE": "1"})

    skip_verify_dod = (
        include_verify_dod_test is False
        or (include_verify_dod_test is None and os.environ.get("VERIFY_DOD_NO_RECURSE") == "1")
    )
    test_files = sorted((TERMPROJECT_ROOT / "tests").glob("test_*.py"))
    commands: list[tuple[str, list[str]]] = []
    for tf in test_files:
        if skip_verify_dod and tf.name == "test_verify_dod.py":
            continue
        mod = f"tests.{tf.stem}"
        commands.append((mod, [py, "-m", mod]))
    for mod in _SELFTEST_MODULES:
        commands.append((f"{mod} --selftest", [py, "-m", mod, "--selftest"]))

    failed_modules: list[str] = []
    passed_count = 0
    for label, cmd in commands:
        proc = subprocess.run(cmd, cwd=TERMPROJECT_ROOT, env=env, capture_output=True, text=True, check=False)
        if proc.returncode == 0:
            passed_count += 1
        else:
            err_tail = (proc.stderr or proc.stdout).strip().splitlines()[-1:] or [""]
            failed_modules.append(f"{label}(rc={proc.returncode}: {err_tail[0][:120]})")

    total = len(commands)
    failed_count = len(failed_modules)
    passed = failed_count == 0 and total > 0
    actual = {"total": total, "passed": passed_count, "failed": failed_count}
    threshold = {"failed": 0}
    detail = f"all {total} suites passed" if passed else f"failed: {'; '.join(failed_modules)}"
    return GateResult(name=name, passed=passed, actual=actual, threshold=threshold, detail=detail)


def _is_excluded_dirty_rel(rel: str) -> bool:
    norm = rel.replace("\\", "/")
    if norm == "AGENTS.md":
        return True
    if norm.startswith(_AGENT_DIR_PREFIX) or norm == ("ag" + "ent"):
        return True
    if Path(norm).name.startswith(".env"):
        return True
    if norm.startswith(("termproject/jetson_ws/", "termproject/runs/", "termproject/logs/")):
        return True
    if norm.startswith("termproject/reports/") and not norm.startswith("termproject/reports/dod/"):
        return True
    return False


def _collect_hygiene_scan_paths(root: Path, failures: list[str]) -> list[Path]:
    ls_proc = _run_git(root, ["-c", "core.quotePath=false", "ls-files"])
    if ls_proc.returncode != 0:
        failures.append(f"git ls-files failed: {(ls_proc.stderr or ls_proc.stdout).strip()}")
    else:
        tracked_restricted = [ln for ln in ls_proc.stdout.splitlines() if ln.startswith(_AGENT_DIR_PREFIX)]
        if tracked_restricted:
            failures.append(f"tracked restricted path(s): {tracked_restricted[:5]}")

    candidates: list[Path] = []
    candidates.extend(sorted((root / "docs").glob("*.md")))
    for single in (
        root / "README.md",
        root / "termproject/README.md",
        root / "termproject/real/config/real.yaml",
        root / "termproject/real/config/homography.yaml",
        root / "termproject/real/config/occlusion_model.yaml",
        root / "termproject/real/config/servo_fit.yaml",
    ):
        if single.is_file():
            candidates.append(single)
    candidates.extend(sorted((root / "termproject/real/config/r1").glob("*.yaml")))
    candidates.extend(sorted((root / "termproject/pickplace").glob("*.py")))
    candidates.extend(sorted((root / "termproject/real").glob("*.py")))
    for dod_file in (
        root / "termproject/tools/verify_dod.py",
        root / "termproject/tools/dod_checks_static.py",
        root / "termproject/tools/dod_checks_sim.py",
        root / "termproject/tools/dod_checks_deliverable.py",
        root / "termproject/tools/make_submission_zip.py",
        root / "termproject/tools/check_runner_parity.py",
        root / "termproject/tools/check_front_gate.py",
        root / "termproject/tests/test_verify_dod.py",
    ):
        if dod_file.is_file():
            candidates.append(dod_file)
    dod_reports_dir = root / "termproject/reports/dod"
    if dod_reports_dir.is_dir():
        candidates.extend(sorted(dod_reports_dir.glob("*.json")))

    st_proc = _run_git(
        root,
        [
            "-c",
            "core.autocrlf=true",
            "-c",
            "core.quotePath=false",
            "status",
            "--porcelain",
            "-uall",
        ],
    )
    if st_proc.returncode != 0:
        failures.append(f"git status failed: {(st_proc.stderr or st_proc.stdout).strip()}")
    else:
        for line in st_proc.stdout.splitlines():
            if len(line) < 4:
                continue
            path_part = line[3:]
            if " -> " in path_part:
                path_part = path_part.split(" -> ", 1)[1]
            if len(path_part) >= 2 and path_part[0] == '"' and path_part[-1] == '"':
                path_part = path_part[1:-1]
            rel = path_part.replace("\\", "/")
            if _is_excluded_dirty_rel(rel):
                continue
            p = root / rel
            if p.is_file() and p.suffix.lower() in _TEXT_SCAN_EXTS:
                candidates.append(p)

    seen: set[Path] = set()
    unique: list[Path] = []
    for p in candidates:
        rp = p.resolve()
        if rp not in seen:
            seen.add(rp)
            unique.append(p)
    return unique


def _scan_text_hygiene(text: str, suffix: str) -> list[str]:
    hits: list[str] = []
    for label, pat in (
        ("home_path", _HOME_USER_RE),
        ("win_users_path", _WIN_USERS_RE),
        ("restricted_dir_ref", _AGENT_REF_RE),
    ):
        m = pat.search(text)
        if m:
            hits.append(f"{label}({m.group(0)!r})")
    suf = suffix.lower()
    if suf in _DOC_BRACE_EXTS:
        m = _BRACE_DOC_RE.search(text)
        if m:
            hits.append(f"template_braces({m.group(0)!r})")
    elif suf == ".py":
        m = _BRACE_PY_RE.search(text)
        if m:
            hits.append(f"template_braces({m.group(0)!r})")
    return hits


def check_hygiene(
    repo_root: Path | str | None = None,
    target_paths: Sequence[Path | str] | None = None,
) -> GateResult:
    """Scan active docs, configs, runtime, DoD files, and dirty targets for hygiene violations."""
    name = "G_HYGIENE"
    root = Path(repo_root) if repo_root is not None else REPO_ROOT
    failures: list[str] = []

    if target_paths is not None:
        scan_paths: list[Path] = []
        for raw in target_paths:
            p = Path(raw)
            if not p.is_absolute():
                p = root / p
            if not p.is_file():
                failures.append(f"missing target path: {raw}")
            else:
                scan_paths.append(p)
    else:
        scan_paths = _collect_hygiene_scan_paths(root, failures)

    findings: list[str] = []
    for p in scan_paths:
        text = p.read_text(encoding="utf-8", errors="replace")
        hits = _scan_text_hygiene(text, p.suffix)
        if hits:
            try:
                disp = p.resolve().relative_to(root.resolve()).as_posix()
            except ValueError:
                disp = str(p)
            findings.append(f"{disp}: {', '.join(hits)}")

    all_issues = failures + findings
    passed = len(all_issues) == 0
    actual = {"scanned_files": len(scan_paths), "violations": len(all_issues)}
    threshold = {"violations": 0}
    detail = f"hygiene clean ({len(scan_paths)} files)" if passed else "; ".join(all_issues[:10])
    return GateResult(name=name, passed=passed, actual=actual, threshold=threshold, detail=detail)


def check_nominal_official(
    run: str = "A_front_p25_h1",
    which: str = "final",
    env_exp: str = "config/exp_A_front_v2_eval_nominal.yaml",
) -> GateResult:
    """Evaluate official seeds 0..9 in memory under nominal config."""
    name = "G_NOMINAL"
    threshold = {
        "episodes": 10,
        "successes": 10,
        "oneshot": 10,
        "min_margin_mm_gt": 0.0,
        "max_sim_time_s_le": 30.0,
    }
    run_dir = TERMPROJECT_ROOT / "runs" / run
    run_cfg_path = run_dir / "run_config.yaml"
    policy_path = run_dir / f"policy_{which}.zip"
    exp_path = Path(env_exp) if Path(env_exp).is_absolute() else TERMPROJECT_ROOT / env_exp

    try:
        cfg = _load_yaml_dict(run_cfg_path)
        env_over = yaml.safe_load(exp_path.read_text(encoding="utf-8")) or {}
        cfg = deep_update(cfg, env_over)
        model = load_policy(policy_path, cfg["training"]["algorithm"])
        seeds = list(cfg["evaluation"]["official_seeds"])
    except Exception as exc:
        return GateResult(name, False, {}, threshold, f"setup failed: {exc}")

    env = PickPlaceEnv(config=cfg)
    try:
        rows = [run_episode(model, env, int(seed)) for seed in seeds]
    finally:
        env.close()

    if not rows:
        return GateResult(name, False, {"episodes": 0}, threshold, "no official seeds evaluated")

    episodes = len(rows)
    successes = sum(1 for r in rows if bool(r["success"]))
    oneshot = sum(1 for r in rows if bool(r["success"]) and int(r["drops"]) == 0)
    min_margin_mm = min(float(r["final_margin_mm"]) for r in rows)
    max_sim_time_s = max(float(r["sim_time_s"]) for r in rows)
    expected_video_frames = (
        sum(1 + int(r.get("steps", round(float(r["sim_time_s"]) * 20))) for r in rows)
        + episodes * 40
        + 120
    )

    passed = (
        episodes == 10
        and successes == 10
        and oneshot == 10
        and min_margin_mm > 0.0
        and max_sim_time_s <= 30.0
    )
    actual = {
        "episodes": episodes,
        "successes": successes,
        "oneshot": oneshot,
        "min_margin_mm": round(min_margin_mm, 3),
        "max_sim_time_s": round(max_sim_time_s, 3),
        "expected_video_frames": expected_video_frames,
        "rows": rows,
    }
    detail = (
        f"nominal {successes}/{episodes}, oneshot {oneshot}/{episodes}, "
        f"min_margin={min_margin_mm:.2f} mm, max_t={max_sim_time_s:.2f} s"
    )
    return GateResult(name=name, passed=passed, actual=actual, threshold=threshold, detail=detail)


def check_submission_video(
    video_path: Path | str | None = None,
    min_frames: int = 2000,
    **kwargs: Any,
) -> GateResult:
    """Delegate video deliverable checks to tools.dod_checks_deliverable."""
    from tools.dod_checks_deliverable import check_submission_video as _impl

    return _impl(video_path=video_path, min_frames=min_frames, **kwargs)


def _parse_flag(raw: str) -> int:
    val = float(raw)
    if not math.isfinite(val):
        raise ValueError(f"non-finite flag: {raw!r}")
    iv = int(round(val))
    if abs(val - iv) > 1e-6:
        raise ValueError(f"non-integer flag: {raw!r}")
    return iv


def _evaluate_single_real_csv(
    path: Path,
    *,
    min_lift_z_m: float = 0.015,
    spawn_tol_m: float = 0.005,
) -> dict[str, Any]:
    if not path.is_file():
        return {"path": str(path), "valid": False, "passed": False, "reason": "file not found", "max_hold_s": 0.0}

    with path.open("r", newline="", encoding="utf-8", errors="replace") as f:
        rows = list(csv.reader(f))

    if not rows:
        return {"path": str(path), "valid": False, "passed": False, "reason": "empty CSV", "max_hold_s": 0.0}

    header = rows[0]
    if len(header) != 46 or header != EXPECTED_CSV_HEADER:
        return {
            "path": str(path),
            "valid": False,
            "passed": False,
            "reason": f"invalid CSV header (len={len(header)})",
            "max_hold_s": 0.0,
        }

    data_rows = rows[1:]
    if not data_rows:
        return {"path": str(path), "valid": False, "passed": False, "reason": "no data rows", "max_hold_s": 0.0}

    col = {name: idx for idx, name in enumerate(EXPECTED_CSV_HEADER)}
    goal_xy = np.array([0.390, 0.000], dtype=float)

    prev_t: float | None = None
    start_open = False
    start_xy: tuple[float, float] | None = None
    start_in_bounds = False
    max_lift_z_m: float | None = None
    auto_ready_entered = False

    saw_grasp_or_latch = False
    saw_release = False
    released = False
    prev_held_step = False
    hold_s = 0.0
    max_hold_s = 0.0

    for row_num, row in enumerate(data_rows, start=1):
        if len(row) != 46:
            return {
                "path": str(path),
                "valid": False,
                "passed": False,
                "reason": f"row {row_num} has {len(row)} cols != 46",
                "max_hold_s": max_hold_s,
            }
        try:
            t = float(row[col["t"]])
            if not math.isfinite(t):
                raise ValueError("non-finite t")
            if prev_t is not None and t < prev_t:
                return {
                    "path": str(path),
                    "valid": False,
                    "passed": False,
                    "reason": f"non-monotonic t at row {row_num}: {t} < {prev_t}",
                    "max_hold_s": max_hold_s,
                }
            if t > 30.0 + 1e-6:
                return {
                    "path": str(path),
                    "valid": False,
                    "passed": False,
                    "reason": f"t={t} exceeds 30.0 s at row {row_num}",
                    "max_hold_s": max_hold_s,
                }

            q_gripper = float(row[col["q_gripper"]])
            a_grip = float(row[col["a_grip"]])
            est_z = float(row[col["est_z"]])
            cube_visible = _parse_flag(row[col["cube_visible"]])
            grasped_est = _parse_flag(row[col["grasped_est"]])
            release_latched = _parse_flag(row[col["release_latched"]])
            release_open_confirmed = _parse_flag(row[col["release_open_confirmed"]])
            if not (math.isfinite(q_gripper) and math.isfinite(a_grip) and math.isfinite(est_z)):
                raise ValueError("non-finite gripper/est_z telemetry")
        except ValueError as exc:
            return {
                "path": str(path),
                "valid": False,
                "passed": False,
                "reason": f"parse error at row {row_num}: {exc}",
                "max_hold_s": max_hold_s,
            }

        if row_num == 1:
            start_open = q_gripper >= 0.33 and grasped_est == 0

        if row[col["release_state"]].strip().lower() == "auto_ready":
            auto_ready_entered = True

        if grasped_est == 1 and (max_lift_z_m is None or est_z > max_lift_z_m):
            max_lift_z_m = est_z

        margin = -1.0
        if cube_visible == 1:
            try:
                cx = float(row[col["cube_x"]])
                cy = float(row[col["cube_y"]])
                cyaw = float(row[col["cube_yaw"]])
                if math.isfinite(cx) and math.isfinite(cy) and math.isfinite(cyaw):
                    if start_xy is None:
                        start_xy = (cx, cy)
                        start_in_bounds = (
                            (0.270 - float(spawn_tol_m) <= cx <= 0.330 + float(spawn_tol_m))
                            and (-0.060 - float(spawn_tol_m) <= cy <= 0.060 + float(spawn_tol_m))
                        )
                    margin = est_goal_margin(np.array([cx, cy]), cyaw, goal_xy, 0.0125, 0.025)
            except ValueError:
                margin = -1.0

        hold_ok = (
            cube_visible == 1
            and margin > 0.0
            and q_gripper >= 0.33
            and a_grip <= 0.0
            and grasped_est == 0
        )

        is_regrasping = grasped_est == 1 or a_grip > 0.0
        if is_regrasping and release_open_confirmed != 1:
            released = False
            prev_held_step = False
            hold_s = 0.0

        transition_here = (not released) and (
            release_open_confirmed == 1
            or (
                saw_grasp_or_latch
                and q_gripper >= 0.33
                and a_grip <= 0.0
                and grasped_est == 0
                and release_latched == 0
            )
        )

        if transition_here:
            saw_release = True
            released = True
            hold_s = 0.0
            prev_held_step = hold_ok
        elif released:
            if hold_ok:
                if prev_held_step and prev_t is not None:
                    hold_s += t - prev_t
                    if hold_s > max_hold_s:
                        max_hold_s = hold_s
                else:
                    hold_s = 0.0
                    prev_held_step = True
            else:
                hold_s = 0.0
                prev_held_step = False

        if grasped_est == 1 or a_grip > 0.0 or release_latched == 1:
            saw_grasp_or_latch = True
        prev_t = t

    saw_lift = max_lift_z_m is not None and max_lift_z_m >= float(min_lift_z_m)
    trial_passed = bool(
        start_open
        and start_in_bounds
        and saw_lift
        and saw_release
        and max_hold_s >= 2.0 - 1e-6
    )
    if trial_passed:
        reason = "ok"
    elif not start_open:
        reason = "not_open_at_start"
    elif start_xy is None:
        reason = "no_visible_start"
    elif not start_in_bounds:
        reason = f"start_out_of_bounds({start_xy[0]:.3f},{start_xy[1]:.3f})"
    elif not saw_lift:
        z_disp = 0.0 if max_lift_z_m is None else max_lift_z_m
        reason = f"no_lift_evidence(max_z={z_disp:.4f}<{min_lift_z_m})"
    elif not saw_release:
        reason = "no grasp/release"
    else:
        reason = f"max_hold_s={max_hold_s:.3f}<2.0"

    return {
        "path": str(path),
        "valid": True,
        "passed": trial_passed,
        "reason": reason,
        "max_t": prev_t,
        "start_open": start_open,
        "start_xy": list(start_xy) if start_xy is not None else None,
        "start_in_bounds": start_in_bounds,
        "max_lift_z_m": round(max_lift_z_m, 4) if max_lift_z_m is not None else None,
        "saw_lift": saw_lift,
        "saw_release": saw_release,
        "auto_ready_entered": auto_ready_entered,
        "max_hold_s": round(max_hold_s, 4),
    }


def check_real_trials(
    csv_paths: Sequence[Path | str],
    min_pass: int = 3,
    min_trials: int = 4,
    min_lift_z_m: float = 0.015,
    spawn_tol_m: float = 0.005,
) -> GateResult:
    """Validate real robot trial CSV logs for open start, spawn bounds, lift, release, and >=2.0s goal hold."""
    name = "G_REAL_TRIALS"
    threshold = {
        "min_trials": min_trials,
        "min_pass": min_pass,
        "min_pass_rate": 0.75,
        "hold_s": 2.0,
        "min_lift_z_m": min_lift_z_m,
        "spawn_tol_m": spawn_tol_m,
    }
    paths = [Path(p) for p in csv_paths]
    if not paths:
        return GateResult(name, False, {"trials": 0, "passed": 0}, threshold, "no CSV paths provided")

    results = [
        _evaluate_single_real_csv(p, min_lift_z_m=min_lift_z_m, spawn_tol_m=spawn_tol_m)
        for p in paths
    ]
    invalid = [r for r in results if not r["valid"]]
    passed_count = sum(1 for r in results if r["valid"] and r["passed"])
    total = len(results)
    pass_rate = passed_count / total

    passed = (
        len(invalid) == 0
        and total >= min_trials
        and passed_count >= min_pass
        and pass_rate >= 0.75
    )
    actual = {
        "trials": total,
        "valid": total - len(invalid),
        "passed": passed_count,
        "pass_rate": round(pass_rate, 4),
        "results": results,
    }
    if invalid:
        detail = "; ".join(f"{Path(r['path']).name}: {r['reason']}" for r in invalid)
    elif passed:
        detail = f"real trials {passed_count}/{total} passed ({pass_rate * 100:.1f}%)"
    else:
        failed_info = [f"{Path(r['path']).name}({r['reason']})" for r in results if not r["passed"]]
        detail = f"real trials {passed_count}/{total} ({pass_rate * 100:.1f}%): {', '.join(failed_info)}"
    return GateResult(name=name, passed=passed, actual=actual, threshold=threshold, detail=detail)


def check_submission_archive(zip_path: Path | str) -> GateResult:
    """Delegate submission archive validation to tools.dod_checks_deliverable."""
    from tools.dod_checks_deliverable import check_submission_archive as _impl

    return _impl(zip_path=zip_path)
