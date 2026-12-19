"""Adversarial gate tests for DoD verification checks.

Tests tools.check_runner_parity, tools.dod_checks_static, and tools.dod_checks_sim
using isolated TemporaryDirectory() fixtures and in-memory dicts.
Run: python -m tests.test_verify_dod
"""
from __future__ import annotations

import copy
import csv
import os
import subprocess
import sys
import tempfile
import traceback
import zipfile
from pathlib import Path
from typing import Any

from unittest.mock import patch

import cv2
import numpy as np
import yaml

TERMPROJECT_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = TERMPROJECT_ROOT.parent
if str(TERMPROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(TERMPROJECT_ROOT))

from tools.dod_checks_deliverable import (  # noqa: E402
    check_archive_repro,
    check_determinism,
    check_submission_report,
)
from tools.dod_checks_sim import CONDITIONS_13_ORDER, evaluate_fault_13_results  # noqa: E402
from tools.dod_checks_static import (  # noqa: E402
    EXPECTED_CSV_HEADER,
    GateResult,
    REQUIRED_ARCHIVE_FILES,
    _resolve_git_invocation,
    _to_windows_path,
    check_contract,
    check_csv_schema,
    check_hygiene,
    check_r1_sync,
    check_real_trials,
    check_spec_compliance,
    check_submission_archive,
    check_submission_video,
)
from tools.make_r1_configs import BLOCKS  # noqa: E402
from tools.make_submission_zip import build_submission_zip  # noqa: E402
from tools.sim_faults import load_occlusion_params  # noqa: E402
import tools.verify_dod as verify_dod_mod  # noqa: E402


def _single_thread_env() -> dict[str, str]:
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
    return env


def _write_yaml(path: Path, data: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return path


def _write_mp4(
    path: Path,
    width: int,
    height: int,
    fps: float,
    n_frames: int,
    *,
    blank: bool = False,
    frozen: bool = False,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, float(fps), (int(width), int(height)))
    assert writer.isOpened(), f"failed to open VideoWriter for {path}"
    try:
        for i in range(n_frames):
            frame = np.zeros((int(height), int(width), 3), dtype=np.uint8)
            if not blank:
                idx = 0 if frozen else i
                frame[:, :, 1] = 64
                frame[:, :, 2] = 128
                x0 = (idx * 37) % max(1, int(width) - 80)
                frame[:, x0 : x0 + 80, 0] = 220
                frame[: max(1, int(height) // 4), :, 2] = (40 + idx * 19) % 256
            writer.write(frame)
    finally:
        writer.release()
    return path


def _make_row(overrides: dict[str, Any] | None = None) -> list[str]:
    col = {name: idx for idx, name in enumerate(EXPECTED_CSV_HEADER)}
    vals = ["0.0"] * len(EXPECTED_CSV_HEADER)
    vals[col["recovery_state"]] = "IDLE"
    vals[col["recovery_reason"]] = ""
    vals[col["release_state"]] = "IDLE"
    if overrides:
        for k, v in overrides.items():
            vals[col[k]] = str(v)
    return vals


def _write_real_trial_csv(
    path: Path,
    *,
    header: list[str] | None = None,
    hold_duration_s: float = 2.2,
    start_x: float = 0.300,
    start_y: float = 0.000,
    lift_z: float = 0.045,
    start_closed: bool = False,
    release_x: float = 0.390,
    release_y: float = 0.000,
    release_yaw: float = 0.0,
    max_t_s: float | None = None,
    break_hold_early: bool = False,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    hdr = list(EXPECTED_CSV_HEADER if header is None else header)
    rows: list[list[str]] = [hdr]

    if len(hdr) != 46:
        rows.append(["0.0"] * len(hdr))
        with path.open("w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows(rows)
        return path

    dt = 0.05
    # Row 0: open start state on table
    rows.append(
        _make_row(
            {
                "t": 0.0,
                "q_gripper": 0.15 if start_closed else 0.55,
                "a_grip": 1.0 if start_closed else -1.0,
                "cube_visible": 1,
                "cube_x": start_x,
                "cube_y": start_y,
                "cube_yaw": 0.0,
                "est_z": 0.0077,
                "grasped_est": 1 if start_closed else 0,
            }
        )
    )

    # Phase 1: grasp + lift active (0.05 .. 1.00 s)
    for k in range(1, 20):
        t = round(k * dt, 4)
        rows.append(
            _make_row(
                {
                    "t": t,
                    "q_gripper": 0.17,
                    "a_grip": 1.0,
                    "cube_visible": 0,
                    "cube_x": start_x,
                    "cube_y": start_y,
                    "cube_yaw": 0.0,
                    "est_z": lift_z,
                    "grasped_est": 1,
                    "release_latched": 0,
                    "release_open_confirmed": 0,
                }
            )
        )

    # Phase 2: release at goal and hold
    t_rel = 1.05
    n_hold_steps = max(1, int(round(hold_duration_s / dt)))
    for k in range(n_hold_steps + 1):
        t = round(t_rel + k * dt, 4)
        if max_t_s is not None and k == n_hold_steps:
            t = float(max_t_s)
        vis = 1
        cx = release_x
        if break_hold_early and k >= max(1, n_hold_steps // 2):
            cx = 0.405
        rows.append(
            _make_row(
                {
                    "t": t,
                    "q_gripper": 0.45,
                    "a_grip": -1.0,
                    "cube_visible": vis,
                    "cube_x": cx,
                    "cube_y": release_y,
                    "cube_yaw": release_yaw,
                    "est_z": 0.0077,
                    "grasped_est": 0,
                    "release_latched": 0,
                    "release_open_confirmed": 1 if k == 0 else 0,
                }
            )
        )

    with path.open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(rows)
    return path


def _build_fault13_results(counts: dict[str, int]) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {}
    for cond in CONDITIONS_13_ORDER:
        n_ok = int(counts[cond])
        rows: list[dict[str, Any]] = []
        for seed in range(10):
            ok = seed < n_ok
            rows.append(
                {
                    "seed": seed,
                    "success": ok,
                    "end_reason": "success" if ok else "timeout",
                    "cube_final_dx_mm": 1.5 if ok else 18.0,
                }
            )
        out[cond] = rows
    return out


def test_parity_nonzero_exit_on_mismatch() -> None:
    env = _single_thread_env()

    ok_proc = subprocess.run(
        [sys.executable, "-m", "tools.check_runner_parity", "--run", "A_front_p25_h1", "--which", "final"],
        cwd=TERMPROJECT_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert ok_proc.returncode == 0, f"expected rc=0, got {ok_proc.returncode}: {ok_proc.stdout} {ok_proc.stderr}"
    assert "PARITY OK" in ok_proc.stdout, ok_proc.stdout

    # Inject joint target mismatch
    action_mismatch_code = "\n".join(
        [
            "import sys",
            "import numpy as np",
            "import tools.check_runner_parity as crp",
            "orig = crp.PickPlaceEnv.action_to_joint_target",
            "def bad_atjt(self, action, q_meas):",
            "    q, info = orig(self, action, q_meas)",
            "    q = np.array(q, copy=True)",
            "    q[0] += 0.05",
            "    return q, info",
            "crp.PickPlaceEnv.action_to_joint_target = bad_atjt",
            'sys.argv = ["check_runner_parity", "--steps", "3"]',
            "crp.main()",
        ]
    )
    act_proc = subprocess.run(
        [sys.executable, "-c", action_mismatch_code],
        cwd=TERMPROJECT_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert act_proc.returncode == 1, f"expected rc=1 on action mismatch, got {act_proc.returncode}: {act_proc.stderr}"
    assert "PARITY MISMATCH" in act_proc.stdout, act_proc.stdout

    # Inject observation mismatch
    obs_mismatch_code = "\n".join(
        [
            "import sys",
            "import numpy as np",
            "import tools.check_runner_parity as crp",
            "orig_step = crp.PickPlaceEnv.step",
            "def bad_step(self, action):",
            "    obs, rew, term, trunc, info = orig_step(self, action)",
            "    obs = np.array(obs, copy=True)",
            "    obs[0] += 0.05",
            "    return obs, rew, term, trunc, info",
            "crp.PickPlaceEnv.step = bad_step",
            'sys.argv = ["check_runner_parity", "--steps", "3"]',
            "crp.main()",
        ]
    )
    obs_proc = subprocess.run(
        [sys.executable, "-c", obs_mismatch_code],
        cwd=TERMPROJECT_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert obs_proc.returncode == 1, f"expected rc=1 on obs mismatch, got {obs_proc.returncode}: {obs_proc.stderr}"
    assert "PARITY MISMATCH" in obs_proc.stdout, obs_proc.stdout


def test_contract_fails_on_vertical_or_hsv_or_min_z() -> None:
    real_repo_res = check_contract(load_yolo=True)
    assert real_repo_res.name == "G_CONTRACT"
    assert real_repo_res.passed, f"real repo check_contract(load_yolo=True) failed: {real_repo_res.detail}"

    base_real_cfg = yaml.safe_load((TERMPROJECT_ROOT / "real/config/real.yaml").read_text(encoding="utf-8"))
    base_run_cfg = yaml.safe_load(
        (TERMPROJECT_ROOT / "runs/A_front_p25_h1/run_config.yaml").read_text(encoding="utf-8")
    )
    det_src = (TERMPROJECT_ROOT / "real/cube_detector.py").read_text(encoding="utf-8")

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        runs_dir = root / "runs"
        run_dir = runs_dir / "A_front_p25_h1"
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "policy_final.zip").write_bytes(b"PK\x05\x06" + b"\x00" * 18)

        real_yaml = root / "real.yaml"
        run_cfg_yaml = run_dir / "run_config.yaml"
        det_py = root / "cube_detector.py"

        def reset_clean() -> None:
            _write_yaml(real_yaml, copy.deepcopy(base_real_cfg))
            _write_yaml(run_cfg_yaml, copy.deepcopy(base_run_cfg))
            det_py.write_text(det_src, encoding="utf-8")

        reset_clean()
        clean_res = check_contract(
            real_yaml_path=real_yaml,
            runs_dir=runs_dir,
            load_yolo=False,
            cube_detector_path=det_py,
        )
        assert clean_res.passed, f"clean temp contract failed: {clean_res.detail}"

        # a) approach = "down"
        reset_clean()
        mut_run = copy.deepcopy(base_run_cfg)
        mut_run["control"]["approach"] = "down"
        _write_yaml(run_cfg_yaml, mut_run)
        res_down = check_contract(
            real_yaml_path=real_yaml,
            runs_dir=runs_dir,
            load_yolo=False,
            cube_detector_path=det_py,
        )
        assert not res_down.passed, "expected failure when control.approach='down'"

        # b) grasp_min_z_m = 0.007
        reset_clean()
        mut_real = copy.deepcopy(base_real_cfg)
        mut_real["runner"]["by_approach"]["front_tilt"]["grasp_min_z_m"] = 0.007
        _write_yaml(real_yaml, mut_real)
        res_minz = check_contract(
            real_yaml_path=real_yaml,
            runs_dir=runs_dir,
            load_yolo=False,
            cube_detector_path=det_py,
        )
        assert not res_minz.passed, "expected failure when grasp_min_z_m=0.007"

        # c) detector.model = "real/models/wrong.pt"
        reset_clean()
        mut_real = copy.deepcopy(base_real_cfg)
        mut_real["detector"]["model"] = "real/models/wrong.pt"
        _write_yaml(real_yaml, mut_real)
        res_model = check_contract(
            real_yaml_path=real_yaml,
            runs_dir=runs_dir,
            load_yolo=False,
            cube_detector_path=det_py,
        )
        assert not res_model.passed, "expected failure when detector.model='real/models/wrong.pt'"

        # d1) top-level HSV key in detector
        reset_clean()
        mut_real = copy.deepcopy(base_real_cfg)
        mut_real["detector"]["hsv_ranges"] = [{"low": [3, 100, 110], "high": [15, 255, 255]}]
        _write_yaml(real_yaml, mut_real)
        res_hsv_key = check_contract(
            real_yaml_path=real_yaml,
            runs_dir=runs_dir,
            load_yolo=False,
            cube_detector_path=det_py,
        )
        assert not res_hsv_key.passed, "expected failure when detector has top-level hsv_ranges"

        # d2) inRange in temp cube_detector.py
        reset_clean()
        det_py.write_text(det_src + "\n# simulated drift: cv2.inRange(hsv, lo, hi)\n", encoding="utf-8")
        res_inrange = check_contract(
            real_yaml_path=real_yaml,
            runs_dir=runs_dir,
            load_yolo=False,
            cube_detector_path=det_py,
        )
        assert not res_inrange.passed, "expected failure when cube_detector.py contains inRange"

        # Missing YOLO weight with load_yolo=True fails cleanly
        reset_clean()
        mut_real = copy.deepcopy(base_real_cfg)
        mut_real["detector"]["model"] = str(root / "missing" / "cube_obb.pt")
        _write_yaml(real_yaml, mut_real)
        res_missing_yolo = check_contract(
            real_yaml_path=real_yaml,
            runs_dir=runs_dir,
            load_yolo=True,
            cube_detector_path=det_py,
        )
        assert not res_missing_yolo.passed, "expected failure when YOLO weight path is missing"
        assert res_missing_yolo.actual.get("yolo_loaded") is False


def test_r1_sync_fails_on_drift() -> None:
    base_real_cfg = yaml.safe_load((TERMPROJECT_ROOT / "real/config/real.yaml").read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        real_yaml = _write_yaml(root / "real.yaml", copy.deepcopy(base_real_cfg))
        r1_dir = root / "r1"
        for name, over in BLOCKS.items():
            cfg = copy.deepcopy(base_real_cfg)
            cfg["runner"].update(copy.deepcopy(over))
            _write_yaml(r1_dir / f"{name}.yaml", cfg)

        res_ok = check_r1_sync(real_yaml_path=real_yaml, r1_dir=r1_dir)
        assert res_ok.name == "G_R1_SYNC"
        assert res_ok.passed, f"expected clean r1 sync PASS: {res_ok.detail}"

        r1a_path = r1_dir / "r1a.yaml"
        r1a_cfg = yaml.safe_load(r1a_path.read_text(encoding="utf-8"))
        r1a_cfg["runner"]["trim_ki"] = 9.99
        _write_yaml(r1a_path, r1a_cfg)

        res_drift = check_r1_sync(real_yaml_path=real_yaml, r1_dir=r1_dir)
        assert res_drift.name == "G_R1_SYNC"
        assert not res_drift.passed, "expected r1 drift to fail"
        assert "r1a.yaml" in res_drift.detail


def test_csv_schema_fails_on_45_cols() -> None:
    assert len(EXPECTED_CSV_HEADER) == 46
    res_ok = check_csv_schema(EXPECTED_CSV_HEADER)
    assert res_ok.name == "G_CSV_SCHEMA"
    assert res_ok.passed, res_ok.detail
    assert res_ok.actual["length"] == 46

    res_default = check_csv_schema()
    assert res_default.passed, res_default.detail

    res_45 = check_csv_schema(EXPECTED_CSV_HEADER[:-1])
    assert res_45.name == "G_CSV_SCHEMA"
    assert not res_45.passed, "expected 45-column schema to fail"
    assert res_45.actual["length"] == 45

    bad_names = list(EXPECTED_CSV_HEADER)
    bad_names[-1] = "wrong_col"
    res_bad_name = check_csv_schema(bad_names)
    assert not res_bad_name.passed, "expected mismatched column name to fail"


def test_video_gate_fails_on_short_or_missing_mp4() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        res_missing = check_submission_video(root / "does_not_exist.mp4")
        assert res_missing.name == "G_VIDEO"
        assert not res_missing.passed, "expected missing mp4 to fail"

        short_mp4 = _write_mp4(root / "short_1280x480.mp4", 1280, 480, 20.0, 10)
        res_short = check_submission_video(short_mp4)
        assert not res_short.passed, "expected 10-frame mp4 to fail default min_frames=2000"
        assert res_short.actual["frame_count"] == 10

        res_short_ok = check_submission_video(short_mp4, min_frames=10)
        assert res_short_ok.passed, f"expected 10-frame mp4 with min_frames=10 to pass: {res_short_ok.detail}"

        bad_res_mp4 = _write_mp4(root / "bad_640x480.mp4", 640, 480, 20.0, 10)
        res_bad_dim = check_submission_video(bad_res_mp4, min_frames=10)
        assert not res_bad_dim.passed, "expected 640x480 mp4 to fail"


def test_fault13_gate_thresholds_and_strict_regression() -> None:
    normal_counts = {
        "ideal_planA": 10,
        "ideal_planA_parallax": 9,
        "occ_real_noise03": 10,
        "sag_n015": 6,
        "sag_n025": 4,
        "sag_n025_parallax": 4,
        "sag_n045": 0,
        "jetson_off": 6,
        "jetson_off_parallax": 6,
        "jetson_ti": 8,
        "jetson_ti_parallax": 9,
        "day1_planA": 3,
        "day1_planA_par": 5,
    }
    assert sum(normal_counts.values()) == 80
    normal_res = _build_fault13_results(normal_counts)
    gate_ok, det_ok = evaluate_fault_13_results(normal_res)
    assert gate_ok.name == "G_FAULT_13"
    assert gate_ok.passed, gate_ok.detail
    assert det_ok["total_success"] == 80

    # 79/130 -> FAIL
    c79 = dict(normal_counts, sag_n015=5)
    gate_79, det_79 = evaluate_fault_13_results(_build_fault13_results(c79))
    assert not gate_79.passed, "expected 79/130 to fail"
    assert det_79["total_success"] == 79

    # 80/130 with sag_n025_parallax=3 (compensated) -> FAIL
    c_sag = dict(normal_counts, sag_n025_parallax=3, sag_n015=7)
    assert sum(c_sag.values()) == 80
    gate_sag, _ = evaluate_fault_13_results(_build_fault13_results(c_sag))
    assert not gate_sag.passed, "expected sag_n025_parallax=3 to fail"

    # 80/130 with ideal_planA_parallax=8 (compensated) -> FAIL
    c_ideal = dict(normal_counts, ideal_planA_parallax=8, sag_n015=7)
    assert sum(c_ideal.values()) == 80
    gate_ideal, _ = evaluate_fault_13_results(_build_fault13_results(c_ideal))
    assert not gate_ideal.passed, "expected ideal_planA_parallax=8 to fail"

    # 80/130 with day1_planA_par=4 (compensated) -> FAIL
    c_day1 = dict(normal_counts, day1_planA_par=4, sag_n015=7)
    assert sum(c_day1.values()) == 80
    gate_day1, _ = evaluate_fault_13_results(_build_fault13_results(c_day1))
    assert not gate_day1.passed, "expected day1_planA_par=4 to fail"

    # Baseline comparison with 1 regression + 1 improvement (same 80/130 total)
    baseline_snapshot = {
        "schema_version": 1,
        "fault_13": {
            "conditions": {
                cond: {"success": normal_counts[cond], "n": 10, "rows": rows}
                for cond, rows in normal_res.items()
            }
        },
    }
    flipped_cur = copy.deepcopy(normal_res)
    # sag_n015: seed 0 True->False, seed 6 False->True
    flipped_cur["sag_n015"][0]["success"] = False
    flipped_cur["sag_n015"][0]["end_reason"] = "timeout"
    flipped_cur["sag_n015"][6]["success"] = True
    flipped_cur["sag_n015"][6]["end_reason"] = "success"

    gate_strict_fail, det_strict_fail = evaluate_fault_13_results(
        flipped_cur, baseline_data=baseline_snapshot, strict_no_regression=True
    )
    assert not gate_strict_fail.passed, "expected strict_no_regression=True to fail on 1 regression"
    assert len(det_strict_fail["regressions"]) == 1
    assert det_strict_fail["regressions"][0]["condition"] == "sag_n015"
    assert det_strict_fail["regressions"][0]["seed"] == 0

    gate_nonstrict_pass, det_nonstrict_pass = evaluate_fault_13_results(
        flipped_cur, baseline_data=baseline_snapshot, strict_no_regression=False
    )
    assert gate_nonstrict_pass.passed, "expected strict_no_regression=False to pass with 80/130"
    assert len(det_nonstrict_pass["regressions"]) == 1

    gate_zero_reg, det_zero_reg = evaluate_fault_13_results(
        normal_res, baseline_data=baseline_snapshot, strict_no_regression=True
    )
    assert gate_zero_reg.passed, f"expected zero regressions to pass strict mode: {gate_zero_reg.detail}"
    assert len(det_zero_reg["regressions"]) == 0


def test_real_trials_gate_pass_and_fail() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        ok1 = _write_real_trial_csv(root / "ok1.csv", hold_duration_s=2.2)
        ok2 = _write_real_trial_csv(root / "ok2.csv", hold_duration_s=2.2)
        ok3 = _write_real_trial_csv(root / "ok3.csv", hold_duration_s=2.2)
        fail_outside = _write_real_trial_csv(root / "fail_outside.csv", hold_duration_s=2.2, release_x=0.405)
        fail_short_hold = _write_real_trial_csv(root / "fail_short.csv", hold_duration_s=1.8)
        fail_broken_hold = _write_real_trial_csv(root / "fail_broken.csv", hold_duration_s=2.2, break_hold_early=True)
        fail_t_gt_30 = _write_real_trial_csv(root / "fail_t31.csv", hold_duration_s=2.2, max_t_s=30.5)
        fail_45_cols = _write_real_trial_csv(root / "fail_45.csv", header=EXPECTED_CSV_HEADER[:-1])

        res_3_of_4 = check_real_trials([ok1, ok2, ok3, fail_outside])
        assert res_3_of_4.name == "G_REAL_TRIALS"
        assert res_3_of_4.passed, f"expected 3/4 to pass: {res_3_of_4.detail}"
        assert res_3_of_4.actual["passed"] == 3
        assert res_3_of_4.actual["results"][3]["passed"] is False

        res_2_of_4 = check_real_trials([ok1, ok2, fail_outside, fail_short_hold])
        assert not res_2_of_4.passed, "expected 2/4 to fail"
        assert res_2_of_4.actual["passed"] == 2

        for bad_csv in (fail_short_hold, fail_broken_hold, fail_outside, fail_t_gt_30, fail_45_cols):
            res_batch = check_real_trials([ok1, ok2, fail_outside, bad_csv])
            assert not res_batch.passed, f"expected batch with {bad_csv.name} to fail"
            assert res_batch.actual["results"][3]["passed"] is False, (
                f"expected {bad_csv.name} trial itself to fail"
            )

        # Invalid CSV (t > 30.0 or 45 cols) fails gate even with 3 other passing trials
        for invalid_csv in (fail_t_gt_30, fail_45_cols):
            res_inv = check_real_trials([ok1, ok2, ok3, invalid_csv])
            assert not res_inv.passed, f"expected invalid CSV {invalid_csv.name} to fail gate"
            assert res_inv.actual["results"][3]["valid"] is False


def test_archive_gate_rejects_forbidden_paths() -> None:
    def write_clean_zip(
        zip_path: Path,
        *,
        omit_rel: str | None = None,
        extra_entries: dict[str, bytes] | None = None,
        prefix: str = "",
    ) -> None:
        text_contents = {
            "runs/A_front_p25_h1/run_config.yaml": b"control:\n  approach: front_tilt\n",
            "real/config/real.yaml": b"runner:\n  run: A_front_p25_h1\n",
            "real/config/homography.yaml": b"H: [[1, 0, 0], [0, 1, 0], [0, 0, 1]]\n",
            "real/policy_runner.py": b"# clean policy runner\n",
            "real/cube_detector.py": b"# clean cube detector\n",
            "pickplace/env.py": b"# clean env\n",
        }
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for req in REQUIRED_ARCHIVE_FILES:
                if req == omit_rel:
                    continue
                payload = text_contents.get(req, b"BINARY_PLACEHOLDER")
                zf.writestr(prefix + req, payload)
            if omit_rel != "models/assets/":
                zf.writestr(prefix + "models/assets/work_sheet_black.png", b"PNG_PLACEHOLDER")
            if extra_entries:
                for k, v in extra_entries.items():
                    zf.writestr(k, v)

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)

        clean_zip = root / "clean.zip"
        write_clean_zip(clean_zip)
        res_clean = check_submission_archive(clean_zip)
        assert res_clean.name == "G_ARCHIVE"
        assert res_clean.passed, res_clean.detail

        wrapped_zip = root / "wrapped.zip"
        write_clean_zip(wrapped_zip, prefix="termproject/")
        res_wrapped = check_submission_archive(wrapped_zip)
        assert res_wrapped.passed, res_wrapped.detail

        forbidden_cases = [
            ("reserved_dir", {"ag" + "ent/x.md": b"# forbidden\n"}),
            ("yolo_log", {"logs/yolo/a.jpg": b"jpgbytes"}),
            ("checkpoints", {"runs/A_front_p25_h1/checkpoints/ckpt.zip": b"zipbytes"}),
            ("dotenv", {".env": b"SECRET=1\n"}),
            ("pycache", {"pickplace/__pycache__/env.cpython-312.pyc": b"\x00\x01"}),
            ("home_in_py", {"pickplace/helper.py": ("P = '" + "/ho" + "me/someuser/ws'\n").encode("utf-8")}),
            (
                "win_users_in_py",
                {"pickplace/win_helper.py": ("P = r'" + "C:" + chr(92) + "Users" + chr(92) + "someone'\n").encode("utf-8")},
            ),
        ]
        for label, extra in forbidden_cases:
            zpath = root / f"bad_{label}.zip"
            write_clean_zip(zpath, extra_entries=extra)
            res = check_submission_archive(zpath)
            assert not res.passed, f"expected archive with {label} to fail"

        missing_zip = root / "missing_required.zip"
        write_clean_zip(missing_zip, omit_rel=REQUIRED_ARCHIVE_FILES[-1])
        res_missing = check_submission_archive(missing_zip)
        assert not res_missing.passed, "expected archive missing required file to fail"

        no_assets_zip = root / "missing_assets.zip"
        write_clean_zip(no_assets_zip, omit_rel="models/assets/")
        res_no_assets = check_submission_archive(no_assets_zip)
        assert not res_no_assets.passed, "expected archive missing models/assets/ to fail"


def test_hygiene_rejects_forbidden_tokens() -> None:
    self_res = check_hygiene(repo_root=REPO_ROOT, target_paths=[Path(__file__)])
    assert self_res.passed, f"test_verify_dod.py itself failed hygiene: {self_res.detail}"

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        clean_py = root / "clean.py"
        clean_py.write_text('CFG = {"a": {"b": 1' + chr(125) * 2 + "\n", encoding="utf-8")
        clean_md = root / "clean.md"
        clean_md.write_text("# Clean Doc\nNo forbidden tokens here.\n", encoding="utf-8")

        res_ok = check_hygiene(repo_root=root, target_paths=[clean_py, clean_md])
        assert res_ok.name == "G_HYGIENE"
        assert res_ok.passed, res_ok.detail

        open_b = chr(123) * 2
        close_b = chr(125) * 2
        bad_cases = [
            ("md_braces", root / "bad.md", f"# Doc\nValue: {open_b}template{close_b}\n"),
            ("py_braces", root / "bad_tpl.py", f'VAL = "{open_b}placeholder{close_b}"\n'),
            ("home_user", root / "bad_home.py", 'P = "' + "/ho" + "me/someuser/proj" + '"\n'),
            (
                "win_users_backslash",
                root / "bad_win.py",
                'P = r"' + "C:" + chr(92) + "Users" + chr(92) + "someone" + '"\n',
            ),
            (
                "win_users_slash",
                root / "bad_win_fwd.py",
                'P = "' + "C:" + "/" + "Users/someone" + '"\n',
            ),
            ("reserved_ref", root / "bad_ref.md", "See " + "ag" + "ent/secret.md for details.\n"),
        ]
        for label, fpath, content in bad_cases:
            fpath.write_text(content, encoding="utf-8")
            res_bad = check_hygiene(repo_root=root, target_paths=[fpath])
            assert not res_bad.passed, f"expected hygiene failure for {label}"
            assert res_bad.actual["violations"] >= 1


def test_resolve_git_invocation_wsl_windows_worktree() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / ".git").mkdir()
        assert _resolve_git_invocation(root) == ("git", str(root), [])

    with tempfile.TemporaryDirectory() as tmp:
        wt_root = Path(tmp)
        (wt_root / ".git").write_text(
            "gitdir: X:/fake/repo/.git/worktrees/w1\n",
            encoding="utf-8",
        )
        with (
            patch("tools.dod_checks_static.os.name", "posix"),
            patch("tools.dod_checks_static.shutil.which", side_effect=lambda cmd: f"/bin/{cmd}" if cmd == "git.exe" else None),
            patch("tools.dod_checks_static._to_windows_path", return_value="X:\\fake\\worktree"),
        ):
            assert _resolve_git_invocation(wt_root) == (
                "git.exe",
                "X:\\fake\\worktree",
                ["-c", "core.longpaths=true"],
            )

    with patch("tools.dod_checks_static.shutil.which", return_value=None):
        assert _to_windows_path(Path("/mnt/d/work/repo")) == "D:\\work\\repo"
        assert _to_windows_path(Path("/mnt/e")) == "E:\\"


def _write_synthetic_pdf(path: Path, body_text: str = "Report Placeholder", *, include_eof: bool = True) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    safe = body_text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    stream = f"BT /F1 12 Tf 72 720 Td ({safe}) Tj ET".encode("utf-8")
    objs = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R >>\nendobj\n",
        (
            f"4 0 obj\n<< /Length {len(stream)} >>\nstream\n".encode("ascii")
            + stream
            + b"\nendstream\nendobj\n"
        ),
    ]
    buf = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = [0]
    for obj in objs:
        offsets.append(len(buf))
        buf.extend(obj)
    xref_pos = len(buf)
    buf.extend(f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode("ascii"))
    for off in offsets[1:]:
        buf.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    buf.extend(f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n".encode("ascii"))
    if include_eof:
        buf.extend(b"%%EOF\n")
    path.write_bytes(bytes(buf))
    return path


def test_occlusion_calibration_fail_fast() -> None:
    params = load_occlusion_params("real")
    assert abs(float(params["bias_start_m"]) - 0.0339) < 1e-9, params
    assert abs(float(params["loss_dist_m"]) - 0.0216) < 1e-9, params
    assert abs(float(params["bias_max_m"]) - 0.0101) < 1e-9, params

    with tempfile.TemporaryDirectory() as tmp:
        missing = Path(tmp) / "missing_occlusion.yaml"
        raised = False
        try:
            load_occlusion_params("real", yaml_path=missing)
        except FileNotFoundError:
            raised = True
        assert raised, "expected FileNotFoundError when occlusion calibration file is missing"


def test_contract_allows_internal_tuning_change() -> None:
    base_real_cfg = yaml.safe_load((TERMPROJECT_ROOT / "real/config/real.yaml").read_text(encoding="utf-8"))
    base_run_cfg = yaml.safe_load(
        (TERMPROJECT_ROOT / "runs/A_front_p25_h1/run_config.yaml").read_text(encoding="utf-8")
    )
    base_task_cfg = yaml.safe_load((TERMPROJECT_ROOT / "config/task.yaml").read_text(encoding="utf-8"))
    det_src = (TERMPROJECT_ROOT / "real/cube_detector.py").read_text(encoding="utf-8")

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        runs_dir = root / "runs"
        run_dir = runs_dir / "A_front_p25_h1"
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "policy_final.zip").write_bytes(b"PK\x05\x06" + b"\x00" * 18)

        cfg_dir = root / "config_real"
        cfg_dir.mkdir(parents=True, exist_ok=True)
        for fname in ("homography.yaml", "occlusion_model.yaml", "servo_fit.yaml"):
            (cfg_dir / fname).write_text("ok: true\n", encoding="utf-8")

        real_yaml = _write_yaml(cfg_dir / "real.yaml", copy.deepcopy(base_real_cfg))
        run_cfg_yaml = _write_yaml(run_dir / "run_config.yaml", copy.deepcopy(base_run_cfg))
        task_yaml = _write_yaml(root / "task.yaml", copy.deepcopy(base_task_cfg))
        det_py = root / "cube_detector.py"
        det_py.write_text(det_src, encoding="utf-8")

        # Internal tuning knobs may change for Phase 1-2 improvements without failing contract/spec gates.
        tuned_real = copy.deepcopy(base_real_cfg)
        tuned_real["runner"]["by_approach"]["front_tilt"]["post_release_slew_rad"] = 0.025
        tuned_real["runner"]["by_approach"]["front_tilt"]["carry_max_z_m"] = 0.065
        tuned_real["runner"]["by_approach"]["front_tilt"]["trim_mode"] = "integral"
        _write_yaml(real_yaml, tuned_real)

        res_spec = check_spec_compliance(
            real_yaml_path=real_yaml,
            runs_dir=runs_dir,
            load_yolo=False,
            cube_detector_path=det_py,
            task_yaml_path=task_yaml,
            config_dir=cfg_dir,
        )
        assert res_spec.name == "G_SPEC_COMPLIANCE"
        assert res_spec.passed, res_spec.detail

        res_contract = check_contract(
            real_yaml_path=real_yaml,
            runs_dir=runs_dir,
            load_yolo=False,
            cube_detector_path=det_py,
            task_yaml_path=task_yaml,
            config_dir=cfg_dir,
        )
        assert res_contract.passed, res_contract.detail

        # Official task constant drift must fail.
        bad_task = copy.deepcopy(base_task_cfg)
        bad_task["task"]["hold_time_s"] = 1.0
        _write_yaml(task_yaml, bad_task)
        res_bad_task = check_spec_compliance(
            real_yaml_path=real_yaml,
            runs_dir=runs_dir,
            load_yolo=False,
            cube_detector_path=det_py,
            task_yaml_path=task_yaml,
            config_dir=cfg_dir,
        )
        assert not res_bad_task.passed, "expected hold_time_s=1.0 to fail G_SPEC_COMPLIANCE"
        _write_yaml(task_yaml, copy.deepcopy(base_task_cfg))

        # Safety/anti-regression invariant must fail.
        bad_real = copy.deepcopy(base_real_cfg)
        bad_real["runner"]["by_approach"]["front_tilt"]["grasp_min_z_m"] = 0.007
        _write_yaml(real_yaml, bad_real)
        res_bad_minz = check_spec_compliance(
            real_yaml_path=real_yaml,
            runs_dir=runs_dir,
            load_yolo=False,
            cube_detector_path=det_py,
            task_yaml_path=task_yaml,
            config_dir=cfg_dir,
        )
        assert not res_bad_minz.passed, "expected grasp_min_z_m=0.007 to fail G_SPEC_COMPLIANCE"


def test_video_gate_checks_expected_frames_blank_and_manifest() -> None:
    import json

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        vid = _write_mp4(root / "valid_10f.mp4", 1280, 480, 20.0, 10)
        assert check_submission_video(vid, min_frames=10, expected_frame_count=10).passed
        res_mismatch = check_submission_video(vid, min_frames=10, expected_frame_count=50, frame_count_tol=2)
        assert not res_mismatch.passed, "expected frame count mismatch vs expected_frame_count to fail"

        blank_vid = _write_mp4(root / "blank.mp4", 1280, 480, 20.0, 10, blank=True)
        res_blank = check_submission_video(blank_vid, min_frames=10)
        assert not res_blank.passed, "expected blank black video to fail variance check"

        frozen_vid = _write_mp4(root / "frozen.mp4", 1280, 480, 20.0, 10, frozen=True)
        res_frozen = check_submission_video(frozen_vid, min_frames=10)
        assert not res_frozen.passed, "expected frozen identical-frame video to fail motion check"

        manifest_p = Path(f"{vid}.manifest.json")
        manifest_p.write_text(
            json.dumps(
                {
                    "run": "A_front_p25_h1",
                    "which": "final",
                    "total_frames": 10,
                    "episodes": 10,
                    "successes": 10,
                }
            ),
            encoding="utf-8",
        )
        assert check_submission_video(vid, min_frames=10, manifest_path=manifest_p).passed

        manifest_p.write_text(
            json.dumps(
                {
                    "run": "A_front_p25_h1",
                    "which": "final",
                    "total_frames": 10,
                    "episodes": 10,
                    "successes": 10,
                    "policy_sha256": "0" * 64,
                }
            ),
            encoding="utf-8",
        )
        res_bad_sha = check_submission_video(vid, min_frames=10, manifest_path=manifest_p)
        assert not res_bad_sha.passed, "expected mismatched policy_sha256 in manifest to fail"


def test_real_trials_rejects_push_only_and_oob_start() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        ok1 = _write_real_trial_csv(root / "ok1.csv")
        ok2 = _write_real_trial_csv(root / "ok2.csv")
        fail_outside = _write_real_trial_csv(root / "fail_outside.csv", release_x=0.405)

        push_only = _write_real_trial_csv(root / "push_only.csv", lift_z=0.008)
        res_push = check_real_trials([ok1, ok2, fail_outside, push_only])
        assert not res_push.passed, "expected push-only trial without lift to fail"
        assert res_push.actual["results"][3]["passed"] is False
        assert "no_lift_evidence" in res_push.actual["results"][3]["reason"]

        oob_start = _write_real_trial_csv(root / "oob_start.csv", start_x=0.380)
        res_oob = check_real_trials([ok1, ok2, fail_outside, oob_start])
        assert not res_oob.passed, "expected out-of-bounds start pose to fail"
        assert res_oob.actual["results"][3]["passed"] is False
        assert "start_out_of_bounds" in res_oob.actual["results"][3]["reason"]

        closed_start = _write_real_trial_csv(root / "closed_start.csv", start_closed=True)
        res_closed = check_real_trials([ok1, ok2, fail_outside, closed_start])
        assert not res_closed.passed, "expected closed gripper at start to fail"
        assert "not_open_at_start" in res_closed.actual["results"][3]["reason"]


def test_report_gate_structure_sections_numbers_and_hygiene() -> None:
    good_md = "\n".join(
        [
            "# 최종 보고서",
            "## 1. Task와 구현 방법",
            "Advanced 단일 큐브 Pick-and-Place 과제에서 관측, Action, Reward, 실물 적용을 설계했다.",
            "## 2. 시뮬레이션 결과",
            "Seed 0 1 2 3 4 5 6 7 8 9 기준 10/10 성공을 달성했다.",
            "## 3. 비교실험",
            "동일 조건 비교실험으로 개선 효과를 확인했다.",
            "## 4. 문제 해결 및 분석",
            "발생 원인과 수정 시도, 남은 한계를 분석했다.",
            "## 5. 팀원별 기여",
            "팀원별 기여표로 담당 역할과 산출물을 정리했다.",
        ]
    )
    nominal_rows = [{"seed": s, "success": True} for s in range(10)]

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        pdf_ok = _write_synthetic_pdf(root / "report_ok.pdf", body_text="A_front_p25_h1 final report")
        pdf_trunc = _write_synthetic_pdf(root / "report_trunc.pdf", include_eof=False)
        src_ok = root / "report_ok.md"
        src_ok.write_text(good_md, encoding="utf-8")

        with (
            patch.dict(sys.modules, {"pypdf": None}),
            patch("tools.dod_checks_deliverable.shutil.which", return_value=None),
        ):
            res_ok = check_submission_report(pdf_ok, report_source_path=src_ok, nominal_rows=nominal_rows)
            assert res_ok.name == "G_REPORT"
            assert res_ok.passed, res_ok.detail

            res_trunc = check_submission_report(pdf_trunc, report_source_path=src_ok, nominal_rows=nominal_rows)
            assert not res_trunc.passed, "expected PDF missing %%EOF to fail"

            src_no_contrib = root / "no_contrib.md"
            src_no_contrib.write_text(good_md.rsplit("## 5.", 1)[0], encoding="utf-8")
            res_no_sec5 = check_submission_report(pdf_ok, report_source_path=src_no_contrib, nominal_rows=nominal_rows)
            assert not res_no_sec5.passed, "expected report missing section 5 to fail"

            src_bad_ratio = root / "bad_ratio.md"
            src_bad_ratio.write_text(good_md.replace("10/10", "8/10"), encoding="utf-8")
            res_ratio = check_submission_report(pdf_ok, report_source_path=src_bad_ratio, nominal_rows=nominal_rows)
            assert not res_ratio.passed, "expected mismatched success ratio to fail"

            src_todo = root / "todo.md"
            src_todo.write_text(good_md + "\nTODO: finish later\n", encoding="utf-8")
            res_todo = check_submission_report(pdf_ok, report_source_path=src_todo, nominal_rows=nominal_rows)
            assert not res_todo.passed, "expected TODO placeholder to fail"

            src_priv = root / "priv.md"
            src_priv.write_text(good_md + "\n/ho" + "me/someone/ws\n", encoding="utf-8")
            res_priv = check_submission_report(pdf_ok, report_source_path=src_priv, nominal_rows=nominal_rows)
            assert not res_priv.passed, "expected personal home path in report to fail"

        # Stdlib PDF text extraction works without report_source_path for UTF-8/ASCII PDF streams.
        stream_pdf = _write_synthetic_pdf(
            root / "stream_only.pdf",
            body_text=(
                "Task 관측 Action Reward 실물 시뮬레이션 Seed 0 1 2 3 4 5 6 7 8 9 "
                "10/10 비교실험 문제 해결 한계 팀원별 기여"
            ),
        )
        with (
            patch.dict(sys.modules, {"pypdf": None}),
            patch("tools.dod_checks_deliverable.shutil.which", return_value=None),
        ):
            res_stdlib = check_submission_report(stream_pdf, nominal_rows=nominal_rows)
            assert res_stdlib.passed, res_stdlib.detail
            assert res_stdlib.actual["text_source"] == "pdf_stdlib"


def test_make_submission_zip_deterministic_and_clean_room_repro() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        z1 = root / "sub1.zip"
        z2 = root / "sub2.zip"
        m1 = build_submission_zip(z1)
        m2 = build_submission_zip(z2)
        assert m1["sha256"] == m2["sha256"], (m1["sha256"], m2["sha256"])

        res_arch = check_submission_archive(z1)
        assert res_arch.passed, res_arch.detail

        res_repro = check_archive_repro(z1, seeds=(0, 1))
        assert res_repro.name == "G_ARCHIVE_REPRO"
        assert res_repro.passed, res_repro.detail
        assert res_repro.actual["successes"] == 2

        bad_zip = root / "missing_model.zip"
        with zipfile.ZipFile(z1, "r") as zin, zipfile.ZipFile(bad_zip, "w", compression=zipfile.ZIP_DEFLATED) as zout:
            for info in zin.infolist():
                if info.filename.endswith("models/pickplace_scene_bracket.xml"):
                    continue
                zout.writestr(info.filename, zin.read(info.filename))
        assert not check_submission_archive(bad_zip).passed
        assert not check_archive_repro(bad_zip, seeds=(0,)).passed


def test_deliverable_profile_fails_fast_when_required_args_missing() -> None:
    import json

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        missing_mp4 = root / "missing.mp4"
        receipt = root / "receipt.json"
        mock_nom = GateResult(
            name="G_NOMINAL",
            passed=True,
            actual={
                "episodes": 10,
                "successes": 10,
                "oneshot": 10,
                "min_margin_mm": 4.69,
                "max_sim_time_s": 14.25,
                "expected_video_frames": 3200,
                "rows": [{"seed": s, "success": True, "steps": 270, "sim_time_s": 13.5} for s in range(10)],
            },
            threshold={"episodes": 10, "successes": 10, "oneshot": 10},
            detail="mock nominal",
        )
        ok_gate = lambda gname: GateResult(gname, True, {}, {}, "ok")  # noqa: E731
        with (
            patch.object(verify_dod_mod, "check_spec_compliance", return_value=ok_gate("G_SPEC_COMPLIANCE")),
            patch.object(verify_dod_mod, "check_frozen_files", return_value=ok_gate("G_FROZEN")),
            patch.object(verify_dod_mod, "check_nominal_official", return_value=mock_nom),
            patch.object(verify_dod_mod, "check_hygiene", return_value=ok_gate("G_HYGIENE")),
        ):
            rc = verify_dod_mod.main(
                [
                    "--profile",
                    "deliverable",
                    "--video",
                    str(missing_mp4),
                    "--require-real-logs",
                    "--json-out",
                    str(receipt),
                ]
            )
        assert rc == 1, f"expected rc=1 when deliverable args are missing, got {rc}"
        rep = json.loads(receipt.read_text(encoding="utf-8"))
        by_name = {g["name"]: g for g in rep["gates"]}
        for must_fail in ("G_VIDEO", "G_ARCHIVE", "G_ARCHIVE_REPRO", "G_REPORT", "G_REAL_TRIALS"):
            assert must_fail in by_name, f"missing expected gate {must_fail}"
            assert by_name[must_fail]["passed"] is False, f"expected {must_fail} to fail"


def test_determinism_repeatability() -> None:
    res = check_determinism(seed=0)
    assert res.name == "G_DETERMINISM"
    assert res.passed, res.detail
    assert res.actual["nominal_match"] is True
    assert res.actual["faulted_match"] is True


ALL_TESTS = (
    test_parity_nonzero_exit_on_mismatch,
    test_contract_fails_on_vertical_or_hsv_or_min_z,
    test_r1_sync_fails_on_drift,
    test_csv_schema_fails_on_45_cols,
    test_video_gate_fails_on_short_or_missing_mp4,
    test_fault13_gate_thresholds_and_strict_regression,
    test_real_trials_gate_pass_and_fail,
    test_archive_gate_rejects_forbidden_paths,
    test_hygiene_rejects_forbidden_tokens,
    test_resolve_git_invocation_wsl_windows_worktree,
    test_occlusion_calibration_fail_fast,
    test_contract_allows_internal_tuning_change,
    test_video_gate_checks_expected_frames_blank_and_manifest,
    test_real_trials_rejects_push_only_and_oob_start,
    test_report_gate_structure_sections_numbers_and_hygiene,
    test_make_submission_zip_deterministic_and_clean_room_repro,
    test_deliverable_profile_fails_fast_when_required_args_missing,
    test_determinism_repeatability,
)


def main() -> int:
    failed = 0
    for fn in ALL_TESTS:
        try:
            fn()
            print(f"[PASS] {fn.__name__}")
        except Exception as exc:
            failed += 1
            print(f"[FAIL] {fn.__name__}: {exc}")
            traceback.print_exc()
    print(f"Summary: {len(ALL_TESTS) - failed}/{len(ALL_TESTS)} tests passed")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
