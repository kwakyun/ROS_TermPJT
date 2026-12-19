"""Unified Definition-of-Done (DoD) verification CLI for SO-101 Pick-and-Place.

Usage:
    python -m tools.verify_dod --profile fast
    python -m tools.verify_dod --profile candidate --workers 6
    python -m tools.verify_dod --profile submission --real-logs logs/real/*.csv --zip submission.zip
"""
from __future__ import annotations

import os

# Prevent BLAS/Torch thread oversubscription across CLI and simulation workers.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

TERMPROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(TERMPROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(TERMPROJECT_ROOT))

from tools.dod_checks_deliverable import (  # noqa: E402
    REQUIRED_ARCHIVE_FILES,
    check_archive_repro,
    check_determinism,
    check_submission_archive,
    check_submission_report,
    check_submission_video,
    sha256_file,
)
from tools.dod_checks_sim import (  # noqa: E402
    CONDITIONS_13_ORDER,
    configure_deterministic_runtime,
    run_fault_13_gate,
    run_trial4_gate,
    save_baseline_snapshot,
)
from tools.dod_checks_static import (  # noqa: E402
    REPO_ROOT,
    GateResult,
    _run_git,
    check_contract,
    check_csv_schema,
    check_frozen_files,
    check_hygiene,
    check_nominal_official,
    check_parity_and_front_gate,
    check_r1_sync,
    check_real_trials,
    check_spec_compliance,
    check_unit_and_selftests,
)


def build_parser() -> argparse.ArgumentParser:
    """Construct CLI argument parser for unified DoD verification."""
    ap = argparse.ArgumentParser(
        description="Unified DoD verification gate runner for SO-101 Pick-and-Place.",
    )
    ap.add_argument(
        "--profile",
        choices=["fast", "candidate", "deliverable", "submission"],
        default="fast",
        help=(
            "Gate profile: fast (Tier 1), candidate (Tier 1 + Tier 2), "
            "deliverable (black-box final deliverable completion), or submission (Tier 1 + deliverable)."
        ),
    )
    ap.add_argument(
        "--baseline",
        default=None,
        help="Optional baseline snapshot JSON path for Tier 2 regression comparison.",
    )
    ap.add_argument(
        "--save-baseline",
        default=None,
        help="Optional output snapshot JSON path (written only when all gates pass on candidate).",
    )
    ap.add_argument(
        "--strict-no-regression",
        action="store_true",
        help="Fail Tier 2 fault-13 gate if any previously passing seed regresses vs baseline.",
    )
    ap.add_argument(
        "--min-trial4-lift",
        type=int,
        default=0,
        help="Minimum first_lift count required by Trial 4 gate.",
    )
    ap.add_argument(
        "--min-trial4-success",
        type=int,
        default=2,
        help="Minimum final_success count required by Trial 4 gate.",
    )
    ap.add_argument(
        "--real-logs",
        nargs="*",
        default=None,
        help="Optional real-robot CSV log paths to validate on any profile.",
    )
    ap.add_argument(
        "--require-real-logs",
        action="store_true",
        help="Require --real-logs to be provided (fails G_REAL_TRIALS if omitted).",
    )
    ap.add_argument(
        "--video",
        default=None,
        help="Submission MP4 path (defaults to videos/final_sim_10trials.mp4 on deliverable/submission).",
    )
    ap.add_argument(
        "--video-manifest",
        default=None,
        help="Optional video manifest JSON path for frame/checksum verification.",
    )
    ap.add_argument(
        "--zip",
        default=None,
        help="Submission zip archive path (required on deliverable/submission profiles).",
    )
    ap.add_argument(
        "--report",
        default=None,
        help="Final report PDF path (required on deliverable/submission profiles).",
    )
    ap.add_argument(
        "--report-source",
        default=None,
        help="Optional UTF-8 Markdown/HTML source for G_REPORT when pypdf/pdftotext are unavailable.",
    )
    ap.add_argument(
        "--check-determinism",
        action="store_true",
        help="Run G_DETERMINISM repeated-run repeatability verification.",
    )
    ap.add_argument(
        "--baseline-ref",
        default="HEAD",
        help="Git reference used to verify frozen paths remain unmodified.",
    )
    ap.add_argument(
        "--json-out",
        default=None,
        help="Optional path to write full UTF-8 JSON verification report.",
    )
    ap.add_argument(
        "--workers",
        type=int,
        default=6,
        help="Number of worker processes for Tier 2 simulation gates.",
    )
    return ap


def _compact_value(val: Any, max_len: int = 44) -> str:
    if isinstance(val, str):
        text = val
    elif isinstance(val, (int, float, bool)) or val is None:
        text = str(val)
    else:
        text = json.dumps(val, ensure_ascii=False, separators=(",", ":"), default=str)
    if len(text) > max_len:
        return text[: max_len - 3] + "..."
    return text


def _format_actual(gate: GateResult) -> str:
    a = gate.actual
    name = gate.name
    if name in ("G_CONTRACT", "G_SPEC_COMPLIANCE") and isinstance(a, dict) and ("run" in a or "which" in a):
        return _compact_value(f"{a.get('run')}/{a.get('which')}, yolo={a.get('yolo_loaded')}")
    if name == "G_R1_SYNC" and isinstance(a, list):
        return _compact_value(",".join(str(x) for x in a) if a else "none")
    if name == "G_CSV_SCHEMA" and isinstance(a, dict) and "length" in a and "exact_match" in a:
        return _compact_value(f"len={a['length']}, match={a['exact_match']}")
    if name == "G_FROZEN" and isinstance(a, dict) and a:
        clean_cnt = sum(1 for v in a.values() if v == "clean")
        return _compact_value(f"clean={clean_cnt}/{len(a)}")
    if name == "G_PARITY_FRONT" and isinstance(a, dict) and "parity_ok" in a and "front_ok" in a:
        return _compact_value(f"parity={a['parity_ok']}, front={a['front_ok']}")
    if name == "G_TESTS" and isinstance(a, dict) and {"passed", "total", "failed"}.issubset(a):
        return _compact_value(f"{a['passed']}/{a['total']} (fail={a['failed']})")
    if name == "G_HYGIENE" and isinstance(a, dict) and "scanned_files" in a and "violations" in a:
        return _compact_value(f"files={a['scanned_files']}, viol={a['violations']}")
    if name == "G_FAULT_13" and isinstance(a, dict) and "total_success" in a and "total_episodes" in a:
        parts = [
            f"{a['total_success']}/{a['total_episodes']}",
            f"id={a.get('ideal_planA_parallax')}",
            f"sag={a.get('sag_n025_parallax')}",
            f"d1={a.get('day1_planA_par')}",
        ]
        if "n_regressions" in a:
            parts.append(f"reg={a['n_regressions']}")
        return _compact_value(", ".join(parts))
    if name == "G_TRIAL4" and isinstance(a, dict) and {"first_lift", "final_success", "n_episodes"}.issubset(a):
        return _compact_value(f"lift={a['first_lift']}, succ={a['final_success']}/{a['n_episodes']}")
    if name in ("G_NOMINAL", "G_ARCHIVE_REPRO") and isinstance(a, dict) and {"successes", "episodes", "oneshot"}.issubset(a):
        return _compact_value(
            f"succ={a['successes']}/{a['episodes']}, 1shot={a['oneshot']}, min_m={a.get('min_margin_mm')}"
        )
    if name == "G_VIDEO" and isinstance(a, dict) and {"width", "height", "frame_count"}.issubset(a):
        return _compact_value(f"{a['width']}x{a['height']}@{a.get('fps', 0):.1f}, n={a['frame_count']}")
    if name == "G_REAL_TRIALS" and isinstance(a, dict) and "passed" in a and "trials" in a:
        rate = float(a.get("pass_rate", 0.0)) * 100.0
        return _compact_value(f"{a['passed']}/{a['trials']} ({rate:.1f}%)")
    if name == "G_ARCHIVE" and isinstance(a, dict) and "member_count" in a:
        miss = len(a.get("missing", []))
        dup = len(a.get("duplicates", []))
        return _compact_value(f"files={a['member_count']}, miss={miss}, dup={dup}")
    if name == "G_REPORT" and isinstance(a, dict) and "page_count" in a:
        return _compact_value(f"pages={a['page_count']}, src={a.get('text_source')}")
    if name == "G_DETERMINISM" and isinstance(a, dict) and "nominal_match" in a:
        return _compact_value(f"nom={a['nominal_match']}, flt={a.get('faulted_match')}")
    return _compact_value(a)


def _format_threshold(gate: GateResult) -> str:
    t = gate.threshold
    name = gate.name
    if name in ("G_CONTRACT", "G_SPEC_COMPLIANCE") and isinstance(t, dict) and "run" in t and "approach" in t:
        return _compact_value(f"{t.get('run')}/{t.get('which')}, {t.get('approach')}")
    if name == "G_R1_SYNC" and isinstance(t, list):
        return _compact_value(",".join(str(x) for x in t))
    if name == "G_CSV_SCHEMA" and isinstance(t, dict) and "length" in t:
        return _compact_value(f"len={t['length']}, exact")
    if name == "G_FROZEN" and isinstance(t, dict) and "baseline_ref" in t:
        return _compact_value(f"ref={t['baseline_ref']}")
    if name == "G_PARITY_FRONT" and isinstance(t, dict) and "parity" in t and "front_gate" in t:
        return _compact_value(f"{t['parity']} & {t['front_gate']}")
    if name == "G_TESTS" and isinstance(t, dict) and "failed" in t:
        return _compact_value(f"failed={t['failed']}")
    if name == "G_HYGIENE" and isinstance(t, dict) and "violations" in t:
        return _compact_value(f"viol={t['violations']}")
    if name == "G_FAULT_13" and isinstance(t, dict) and "total" in t:
        parts = [
            f">={t['total']}",
            f"id>={t.get('ideal_planA_parallax')}",
            f"sag>={t.get('sag_n025_parallax')}",
            f"d1>={t.get('day1_planA_par')}",
        ]
        if t.get("strict_no_regression"):
            parts.append("reg=0")
        return _compact_value(", ".join(parts))
    if name == "G_TRIAL4" and isinstance(t, dict) and "min_lift" in t and "min_success" in t:
        return _compact_value(f"lift>={t['min_lift']}, succ>={t['min_success']}")
    if name in ("G_NOMINAL", "G_ARCHIVE_REPRO") and isinstance(t, dict) and "successes" in t and "oneshot" in t:
        return _compact_value(f"{t['successes']}/{t.get('episodes')}, 1shot={t['oneshot']}, m>0, t<=30")
    if name == "G_VIDEO" and isinstance(t, dict) and "width" in t and "min_frames" in t:
        return _compact_value(f"{t['width']}x{t.get('height')}@{t.get('fps')}, n>={t['min_frames']}")
    if name == "G_REAL_TRIALS" and isinstance(t, dict) and "min_pass" in t and "min_trials" in t:
        rate = float(t.get("min_pass_rate", 0.75)) * 100.0
        return _compact_value(f">={t['min_pass']}/{t['min_trials']} (>={rate:.0f}%)")
    if name == "G_ARCHIVE" and isinstance(t, dict) and "required_files" in t:
        return _compact_value(f"req={len(t['required_files'])}, forbidden=0")
    if name == "G_REPORT" and isinstance(t, dict) and "required_sections" in t:
        return _compact_value(f"pages>={t.get('min_pages', 1)}, secs={len(t['required_sections'])}")
    if name == "G_DETERMINISM":
        return "repeat_match=True"
    return _compact_value(t)


def _print_summary_table(profile: str, gates: Sequence[GateResult]) -> None:
    rows = [
        (
            "PASS" if g.passed else "FAIL",
            g.name,
            _format_actual(g),
            _format_threshold(g),
            g.detail,
        )
        for g in gates
    ]
    headers = ("STATUS", "GATE", "ACTUAL", "THRESHOLD", "DETAIL")
    w_status = max(len(headers[0]), *(len(r[0]) for r in rows)) if rows else len(headers[0])
    w_gate = max(len(headers[1]), *(len(r[1]) for r in rows)) if rows else len(headers[1])
    w_act = max(len(headers[2]), *(len(r[2]) for r in rows)) if rows else len(headers[2])
    w_thr = max(len(headers[3]), *(len(r[3]) for r in rows)) if rows else len(headers[3])

    print(f"DoD Verification Summary (profile={profile})")
    print(
        f"{headers[0]:<{w_status}} | "
        f"{headers[1]:<{w_gate}} | "
        f"{headers[2]:<{w_act}} | "
        f"{headers[3]:<{w_thr}} | "
        f"{headers[4]}"
    )
    print(
        f"{'-' * w_status}-+-"
        f"{'-' * w_gate}-+-"
        f"{'-' * w_act}-+-"
        f"{'-' * w_thr}-+-"
        f"{'-' * 24}"
    )
    for status, name, act, thr, detail in rows:
        print(
            f"{status:<{w_status}} | "
            f"{name:<{w_gate}} | "
            f"{act:<{w_act}} | "
            f"{thr:<{w_thr}} | "
            f"{detail}"
        )


def _print_tier2_details(
    fault13_details: dict[str, Any] | None,
    trial4_details: dict[str, Any] | None,
    baseline_arg: str | None,
) -> None:
    if fault13_details is not None:
        counts = fault13_details.get("counts", {})
        conds = fault13_details.get("conditions", {})
        tot_s = fault13_details.get("total_success")
        tot_n = fault13_details.get("total_episodes")
        header = (
            f"\nFault-13 Per-Condition Counts (total={tot_s}/{tot_n}):"
            if tot_s is not None and tot_n is not None
            else "\nFault-13 Per-Condition Counts:"
        )
        print(header)
        for cond in CONDITIONS_13_ORDER:
            succ = counts.get(cond, 0)
            n_ep = conds.get(cond, {}).get("n") if isinstance(conds.get(cond), dict) else None
            val_text = f"{succ}/{n_ep}" if n_ep is not None else str(succ)
            print(f"  {cond:<22}: {val_text}")

        cmp_data = fault13_details.get("baseline_comparison")
        if baseline_arg is not None and isinstance(cmp_data, dict):
            print(
                "\nBaseline Comparison: "
                f"n_regressions={cmp_data.get('n_regressions')}, "
                f"n_improvements={cmp_data.get('n_improvements')}, "
                f"common_n={cmp_data.get('common_n')}, "
                f"delta_mean_dx_mm={cmp_data.get('delta_mean_dx_mm')}, "
                f"gt2_n={cmp_data.get('gt2_n')}, "
                f"gt2_delta_mean_dx_mm={cmp_data.get('gt2_delta_mean_dx_mm')}"
            )
            regs = cmp_data.get("regressions") or []
            if regs:
                print("  Regressions:")
                for reg in regs:
                    print(
                        f"    - condition={reg.get('condition')}, "
                        f"seed={reg.get('seed')}, "
                        f"baseline_end_reason={reg.get('baseline_end_reason')}, "
                        f"current_end_reason={reg.get('current_end_reason')}"
                    )
            else:
                print("  Regressions: none")

    if trial4_details is not None:
        n_ep = trial4_details.get("n_episodes")
        suffix = f"/{n_ep}" if n_ep is not None else ""
        print(
            "\nTrial 4 Summary: "
            f"first_contact={trial4_details.get('first_contact')}{suffix}, "
            f"first_lift={trial4_details.get('first_lift')}{suffix}, "
            f"ever_lifted={trial4_details.get('ever_lifted')}{suffix}, "
            f"final_success={trial4_details.get('final_success')}{suffix}"
        )


def _safe_artifact_label(raw_path: Path) -> str:
    try:
        return raw_path.resolve().relative_to(TERMPROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return raw_path.name


def _collect_artifact_hashes(args: argparse.Namespace) -> dict[str, str]:
    hashes: dict[str, str] = {}
    core_rel_paths = (
        "runs/A_front_p25_h1/policy_final.zip",
        "runs/A_front_p25_h1/run_config.yaml",
        "real/models/cube_obb.pt",
        "real/config/real.yaml",
        "real/config/homography.yaml",
        "real/config/occlusion_model.yaml",
        "real/config/servo_fit.yaml",
    )
    for rel in core_rel_paths:
        p = TERMPROJECT_ROOT / rel
        if p.is_file():
            hashes[rel] = sha256_file(p)
    video_arg = args.video
    if video_arg is None and args.profile in ("deliverable", "submission"):
        default_vid = TERMPROJECT_ROOT / "videos/final_sim_10trials.mp4"
        if default_vid.is_file():
            video_arg = str(default_vid)
    for label, raw in (
        ("video", video_arg),
        ("zip", args.zip),
        ("report", args.report),
    ):
        if raw is not None:
            p = Path(raw)
            if p.is_file():
                hashes[f"input:{label}:{_safe_artifact_label(p)}"] = sha256_file(p)
    if args.real_logs:
        for raw in args.real_logs:
            p = Path(raw)
            if p.is_file():
                hashes[f"input:real_log:{_safe_artifact_label(p)}"] = sha256_file(p)
    return hashes


def _append_archive_gates(gates: list[GateResult], zip_arg: str | None) -> None:
    if zip_arg is None:
        gates.append(
            GateResult(
                name="G_ARCHIVE",
                passed=False,
                actual={"exists": False},
                threshold={"required_files": list(REQUIRED_ARCHIVE_FILES), "require_models_asset": True},
                detail="--zip <submission.zip> is required for deliverable/submission profile",
            )
        )
        gates.append(
            GateResult(
                name="G_ARCHIVE_REPRO",
                passed=False,
                actual={"skipped": False},
                threshold={"episodes": 10, "successes": 10, "oneshot": 10},
                detail="archive repro failed: --zip was not provided",
            )
        )
        return
    arch_gate = check_submission_archive(zip_arg)
    gates.append(arch_gate)
    if arch_gate.passed:
        gates.append(check_archive_repro(zip_arg))
    else:
        gates.append(
            GateResult(
                name="G_ARCHIVE_REPRO",
                passed=False,
                actual={"skipped": False},
                threshold={"episodes": 10, "successes": 10, "oneshot": 10},
                detail="archive repro failed: G_ARCHIVE did not pass",
            )
        )


def _append_real_trials_gate(gates: list[GateResult], args: argparse.Namespace) -> None:
    if args.real_logs is not None:
        gates.append(check_real_trials(args.real_logs))
    elif args.require_real_logs:
        gates.append(
            GateResult(
                name="G_REAL_TRIALS",
                passed=False,
                actual={"trials": 0, "passed": 0},
                threshold={"min_trials": 4, "min_pass": 3, "min_pass_rate": 0.75, "hold_s": 2.0},
                detail="--real-logs is required when --require-real-logs is set",
            )
        )


def _append_deliverable_gates(gates: list[GateResult], args: argparse.Namespace) -> None:
    nominal_gate = check_nominal_official()
    gates.append(nominal_gate)
    nom_rows = nominal_gate.actual.get("rows") if isinstance(nominal_gate.actual, dict) else None
    exp_frames = (
        nominal_gate.actual.get("expected_video_frames") if isinstance(nominal_gate.actual, dict) else None
    )
    gates.append(
        check_submission_video(
            args.video,
            expected_frame_count=exp_frames,
            nominal_rows=nom_rows,
            manifest_path=args.video_manifest,
        )
    )
    _append_archive_gates(gates, args.zip)
    gates.append(
        check_submission_report(
            args.report,
            report_source_path=args.report_source,
            nominal_rows=nom_rows,
        )
    )
    _append_real_trials_gate(gates, args)


def main(argv: Sequence[str] | None = None) -> int:
    """Execute DoD verification gates for the requested profile and return exit status."""
    configure_deterministic_runtime()
    args = build_parser().parse_args(argv)

    gates: list[GateResult] = []
    tier1_gates: list[GateResult] = []
    fault13_gate: GateResult | None = None
    trial4_gate: GateResult | None = None
    fault13_details: dict[str, Any] | None = None
    trial4_details: dict[str, Any] | None = None

    if args.profile in ("fast", "candidate"):
        tier1_gates = [
            check_contract(),
            check_r1_sync(),
            check_csv_schema(),
            check_frozen_files(baseline_ref=args.baseline_ref),
            check_parity_and_front_gate(),
            check_unit_and_selftests(),
            check_hygiene(),
        ]
        gates.extend(tier1_gates)

    if args.profile == "candidate":
        fault13_gate, fault13_details = run_fault_13_gate(
            baseline_path=args.baseline,
            strict_no_regression=args.strict_no_regression,
            workers=args.workers,
        )
        gates.append(fault13_gate)

        trial4_gate, trial4_details = run_trial4_gate(
            min_lift=args.min_trial4_lift,
            min_success=args.min_trial4_success,
            workers=args.workers,
        )
        gates.append(trial4_gate)

    if args.profile == "deliverable":
        gates.append(check_spec_compliance())
        gates.append(check_frozen_files(baseline_ref=args.baseline_ref))
        _append_deliverable_gates(gates, args)
        gates.append(check_hygiene())
    elif args.profile == "submission":
        gates.extend(
            [
                check_spec_compliance(),
                check_r1_sync(),
                check_csv_schema(),
                check_frozen_files(baseline_ref=args.baseline_ref),
                check_parity_and_front_gate(),
                check_unit_and_selftests(),
            ]
        )
        _append_deliverable_gates(gates, args)
        gates.append(check_hygiene())
    else:
        _append_real_trials_gate(gates, args)
        if args.zip is not None:
            gates.append(check_submission_archive(args.zip))
        if args.report is not None:
            gates.append(check_submission_report(args.report, report_source_path=args.report_source))
        if args.video is not None:
            gates.append(check_submission_video(args.video, manifest_path=args.video_manifest))

    if args.check_determinism:
        gates.append(check_determinism())

    all_passed = bool(gates) and all(g.passed for g in gates)

    baseline_saved = False
    baseline_save_note: str | None = None
    if args.save_baseline:
        if args.profile != "candidate":
            baseline_save_note = (
                f"baseline NOT saved to {args.save_baseline}: "
                f"Tier 2 did not run for profile={args.profile!r}"
            )
        elif not all(g.passed for g in tier1_gates):
            failed_t1 = [g.name for g in tier1_gates if not g.passed]
            baseline_save_note = (
                f"baseline NOT saved to {args.save_baseline}: "
                f"Tier 1 gate(s) failed ({', '.join(failed_t1)})"
            )
        elif (
            fault13_gate is None
            or not fault13_gate.passed
            or trial4_gate is None
            or not trial4_gate.passed
        ):
            failed_t2 = [
                g.name
                for g in (fault13_gate, trial4_gate)
                if g is not None and not g.passed
            ]
            baseline_save_note = (
                f"baseline NOT saved to {args.save_baseline}: "
                f"Tier 2 gate(s) failed ({', '.join(failed_t2)})"
            )
        elif not all_passed:
            failed_other = [g.name for g in gates if not g.passed]
            baseline_save_note = (
                f"baseline NOT saved to {args.save_baseline}: "
                f"gate(s) failed ({', '.join(failed_other)})"
            )
        else:
            assert fault13_details is not None
            saved_path = save_baseline_snapshot(
                args.save_baseline,
                fault13_details,
                trial4_details=trial4_details,
            )
            baseline_saved = True
            baseline_save_note = f"saved baseline snapshot to {saved_path}"

    _print_summary_table(args.profile, gates)
    if args.profile == "candidate":
        _print_tier2_details(fault13_details, trial4_details, args.baseline)
    if baseline_save_note is not None:
        print(f"\n[Baseline] {baseline_save_note}")

    if args.json_out is not None:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        git_proc = _run_git(REPO_ROOT, ["rev-parse", "HEAD"])
        git_head = git_proc.stdout.strip() if git_proc.returncode == 0 else ""
        report: dict[str, Any] = {
            "schema_version": 1,
            "profile": args.profile,
            "passed": all_passed,
            "verdict": "DOD PASS" if all_passed else "DOD FAIL",
            "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "git_head": git_head,
            "baseline_ref": args.baseline_ref,
            "artifact_hashes": _collect_artifact_hashes(args),
            "gates": [g.to_dict() for g in gates],
            "fault_13": fault13_details,
            "trial_4": trial4_details,
            "baseline_saved": baseline_saved,
            "baseline_save_path": str(args.save_baseline) if baseline_saved else None,
            "baseline_save_note": baseline_save_note,
        }
        out_path.write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")
        print(f"[Report] wrote {out_path}")

    print("DOD PASS" if all_passed else "DOD FAIL")
    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
