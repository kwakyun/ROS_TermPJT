"""Black-box deliverable verification gates for SO-101 Pick-and-Place.

Validates final submission deliverables (10-trial video, clean reproducible
source archive, report PDF, and deterministic repeatability) strictly against
external task completion criteria in docs/TERM_PROJECT.pdf.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
import zlib
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np

TERMPROJECT_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = TERMPROJECT_ROOT.parent

if str(TERMPROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(TERMPROJECT_ROOT))

from tools.dod_checks_static import (  # noqa: E402
    GateResult,
    REQUIRED_ARCHIVE_FILES,
    _ARCHIVE_TEXT_EXTS,
    _FORBIDDEN_ARCHIVE_PATTERNS,
    _HOME_PREFIX_RE,
    _WIN_USERS_RE,
    _scan_text_hygiene,
    _single_thread_env,
)

_TODO_PLACEHOLDER_RE = re.compile(r"(?<![A-Za-z0-9_])(?:TBD|TODO|FIXME)(?![A-Za-z0-9_])")
_PDF_PAGE_RE = re.compile(rb"/Type\s*/Page(?![a-zA-Z])")
_PDF_STREAM_RE = re.compile(rb"stream\r?\n(.*?)(?:\r?\n)?endstream", re.DOTALL)
_PDF_LITERAL_RE = re.compile(rb"\(((?:\\.|[^\\()])*)\)")
_COLON_UNSAFE_WIN_RE = re.compile(r"^[A-Za-z]:")


def sha256_file(path: Path | str) -> str:
    """Compute streaming SHA-256 hex digest for a file."""
    p = Path(path)
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_expected_video_frames(
    nominal_rows: Sequence[dict[str, Any]],
    fps: int = 20,
    intro_s: float = 1.0,
    outro_s: float = 1.0,
    summary_s: float = 6.0,
) -> int:
    """Compute exact expected frame count produced by pickplace.record_video."""
    ep_frames = 0
    for r in nominal_rows:
        if "steps" in r and r["steps"] is not None:
            steps = int(r["steps"])
        else:
            steps = int(round(float(r["sim_time_s"]) * fps))
        ep_frames += 1 + steps
    card_frames = len(nominal_rows) * (int(intro_s * fps) + int(outro_s * fps)) + int(summary_s * fps)
    return ep_frames + card_frames


def _sample_probe_indices(frame_count: int, max_interior: int = 10) -> list[int]:
    if frame_count <= 0:
        return []
    indices = {0, frame_count - 1}
    if frame_count > 2:
        n_mid = min(max_interior, frame_count - 2)
        for k in range(1, n_mid + 1):
            idx = int(round(k * (frame_count - 1) / (n_mid + 1)))
            indices.add(max(0, min(frame_count - 1, idx)))
    return sorted(indices)


def check_submission_video(
    video_path: Path | str | None = None,
    min_frames: int = 2000,
    *,
    expected_frame_count: int | None = None,
    frame_count_tol: int = 2,
    nominal_rows: Sequence[dict[str, Any]] | None = None,
    manifest_path: Path | str | None = None,
    check_content_variance: bool = True,
) -> GateResult:
    """Validate submission video properties, temporal motion, frame budget, and optional manifest."""
    name = "G_VIDEO"
    vpath = Path(video_path) if video_path is not None else TERMPROJECT_ROOT / "videos/final_sim_10trials.mp4"
    if expected_frame_count is None and nominal_rows is not None:
        expected_frame_count = compute_expected_video_frames(nominal_rows)

    threshold: dict[str, Any] = {
        "width": 1280,
        "height": 480,
        "fps": 20.0,
        "min_frames": min_frames,
        "frame_shape": [480, 1280, 3],
    }
    if expected_frame_count is not None:
        threshold["expected_frame_count"] = int(expected_frame_count)
        threshold["frame_count_tol"] = int(frame_count_tol)

    if not vpath.is_file():
        return GateResult(name, False, {"exists": False, "path": str(vpath)}, threshold, f"missing video: {vpath}")

    cap = cv2.VideoCapture(str(vpath))
    probe_results: dict[int, Any] = {}
    thumbs: list[np.ndarray] = []
    failures: list[str] = []
    width = height = frame_count = 0
    fps = 0.0
    min_frame_std = 0.0
    max_pair_diff = 0.0

    try:
        if not cap.isOpened():
            return GateResult(name, False, {"opened": False, "path": str(vpath)}, threshold, f"cannot open video: {vpath}")
        width = int(round(cap.get(cv2.CAP_PROP_FRAME_WIDTH)))
        height = int(round(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        frame_count = int(round(cap.get(cv2.CAP_PROP_FRAME_COUNT)))

        if width != 1280 or height != 480:
            failures.append(f"resolution {width}x{height} != 1280x480")
        if abs(fps - 20.0) >= 1e-3:
            failures.append(f"fps={fps} != 20.0")
        if frame_count < min_frames:
            failures.append(f"frame_count={frame_count} < {min_frames}")
        if expected_frame_count is not None and abs(frame_count - int(expected_frame_count)) > int(frame_count_tol):
            failures.append(
                f"frame_count={frame_count} != expected {expected_frame_count} (tol={frame_count_tol})"
            )

        probe_indices = _sample_probe_indices(frame_count)
        if probe_indices:
            stds: list[float] = []
            for idx in probe_indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ok, frame = cap.read()
                shape = list(frame.shape) if ok and frame is not None else None
                f_std = round(float(frame.std()), 3) if ok and frame is not None else None
                probe_results[idx] = {"ok": bool(ok), "shape": shape, "std": f_std}
                if not ok or frame is None or tuple(frame.shape) != (480, 1280, 3):
                    failures.append(f"frame {idx} decode failed (ok={ok}, shape={shape})")
                else:
                    stds.append(float(frame.std()))
                    thumbs.append(frame[::8, ::8].astype(np.float32))
            if stds:
                min_frame_std = min(stds)
                if check_content_variance and min_frame_std <= 1.0:
                    failures.append(f"blank/flat frame detected (min std={min_frame_std:.3f} <= 1.0)")
            if len(thumbs) >= 2:
                max_pair_diff = max(
                    float(np.mean(np.abs(a - b))) for a, b in zip(thumbs, thumbs[1:])
                )
                if check_content_variance and max_pair_diff <= 1.0:
                    failures.append(f"frozen/static video frames detected (max pair diff={max_pair_diff:.3f} <= 1.0)")
        else:
            failures.append("frame_count <= 0")
    finally:
        cap.release()

    manifest_checked = False
    mpath: Path | None = None
    if manifest_path is not None:
        mpath = Path(manifest_path)
        if not mpath.is_file():
            failures.append(f"missing video manifest: {mpath}")
            mpath = None
    else:
        auto_manifest = Path(f"{vpath}.manifest.json")
        if auto_manifest.is_file():
            mpath = auto_manifest

    if mpath is not None:
        manifest_checked = True
        try:
            mdata = json.loads(mpath.read_text(encoding="utf-8"))
            if not isinstance(mdata, dict):
                failures.append("video manifest must be a JSON object")
            else:
                if "total_frames" in mdata and int(mdata["total_frames"]) != frame_count:
                    failures.append(
                        f"manifest total_frames={mdata['total_frames']} != video frame_count={frame_count}"
                    )
                exp_ep = len(nominal_rows) if nominal_rows is not None else 10
                if int(mdata.get("episodes", -1)) != exp_ep:
                    failures.append(f"manifest episodes={mdata.get('episodes')} != {exp_ep}")
                min_succ = (
                    sum(1 for r in nominal_rows if bool(r.get("success")))
                    if nominal_rows is not None
                    else 8
                )
                if int(mdata.get("successes", -1)) < min_succ:
                    failures.append(f"manifest successes={mdata.get('successes')} < {min_succ}")
                pol_sha = mdata.get("policy_sha256")
                frozen_pol = TERMPROJECT_ROOT / "runs/A_front_p25_h1/policy_final.zip"
                if (
                    pol_sha
                    and mdata.get("run") == "A_front_p25_h1"
                    and mdata.get("which") == "final"
                    and frozen_pol.is_file()
                ):
                    actual_sha = sha256_file(frozen_pol)
                    if str(pol_sha) != actual_sha:
                        failures.append("manifest policy_sha256 does not match frozen policy_final.zip")
        except Exception as exc:
            failures.append(f"failed to parse video manifest {mpath}: {exc}")

    passed = len(failures) == 0
    actual = {
        "width": width,
        "height": height,
        "fps": fps,
        "frame_count": frame_count,
        "expected_frame_count": expected_frame_count,
        "min_frame_std": round(min_frame_std, 3),
        "max_pair_diff": round(max_pair_diff, 3),
        "manifest_checked": manifest_checked,
        "probes": probe_results,
    }
    detail = (
        f"{width}x{height} @ {fps:.2f} fps, {frame_count} frames OK"
        if passed
        else "; ".join(failures)
    )
    return GateResult(name=name, passed=passed, actual=actual, threshold=threshold, detail=detail)


def _normalize_archive_member(posix_name: str, single_root: str | None) -> str:
    rel = posix_name
    if single_root is not None and rel.startswith(single_root + "/"):
        rel = rel[len(single_root) + 1 :]
        if single_root != "termproject" and rel.startswith("termproject/"):
            rel = rel[len("termproject/") :]
    elif rel.startswith("termproject/"):
        rel = rel[len("termproject/") :]
    return rel


def check_submission_archive(zip_path: Path | str) -> GateResult:
    """Validate deliverable zip structure, forbidden entries, required assets, and absence of personal paths."""
    name = "G_ARCHIVE"
    zp = Path(zip_path)
    threshold = {"required_files": list(REQUIRED_ARCHIVE_FILES), "require_models_asset": True}
    if not zp.is_file():
        return GateResult(name, False, {"exists": False}, threshold, f"archive not found: {zp}")
    if not zipfile.is_zipfile(zp):
        return GateResult(name, False, {"valid_zip": False}, threshold, f"not a valid zip archive: {zp}")

    failures: list[str] = []
    deliverable_counts = {req: 0 for req in REQUIRED_ARCHIVE_FILES}
    models_asset_count = 0

    with zipfile.ZipFile(zp, "r") as zf:
        file_infos = [info for info in zf.infolist() if not info.is_dir() and not info.filename.endswith("/")]
        norm_members: list[tuple[zipfile.ZipInfo, str]] = []
        for info in file_infos:
            posix_name = info.filename.replace("\\", "/")
            if (
                not posix_name
                or posix_name.startswith("/")
                or ".." in posix_name.split("/")
                or _COLON_UNSAFE_WIN_RE.match(posix_name)
            ):
                failures.append(f"unsafe member path: {info.filename!r}")
                continue
            norm_members.append((info, posix_name))

        top_parts = {p.split("/", 1)[0] for _, p in norm_members if "/" in p}
        has_top_level_files = any("/" not in p for _, p in norm_members)
        single_root = next(iter(top_parts)) if (not has_top_level_files and len(top_parts) == 1) else None

        for info, posix_name in norm_members:
            for label, pat in _FORBIDDEN_ARCHIVE_PATTERNS:
                if pat.search(posix_name):
                    failures.append(f"forbidden member ({label}): {posix_name}")
            if _HOME_PREFIX_RE.search(posix_name) or _WIN_USERS_RE.search(posix_name):
                failures.append(f"personal path in member name: {posix_name}")

            rel = _normalize_archive_member(posix_name, single_root)
            if rel in deliverable_counts:
                deliverable_counts[rel] += 1
            if rel.startswith("models/assets/") and rel != "models/assets/":
                models_asset_count += 1

            if Path(posix_name).suffix.lower() in _ARCHIVE_TEXT_EXTS:
                text = zf.read(info).decode("utf-8", errors="replace")
                if _HOME_PREFIX_RE.search(text):
                    failures.append(f"personal home path inside {posix_name}")
                if _WIN_USERS_RE.search(text):
                    failures.append(f"personal Users path inside {posix_name}")

    missing = [req for req, cnt in deliverable_counts.items() if cnt == 0]
    duplicates = [req for req, cnt in deliverable_counts.items() if cnt > 1]
    if missing:
        failures.append(f"missing required files: {missing}")
    if duplicates:
        failures.append(f"duplicate required files: {duplicates}")
    if models_asset_count == 0:
        failures.append("missing MuJoCo asset files under models/assets/")

    passed = len(failures) == 0
    actual = {
        "member_count": len(file_infos),
        "single_root": single_root,
        "models_asset_count": models_asset_count,
        "deliverable_counts": deliverable_counts,
        "missing": missing,
        "duplicates": duplicates,
    }
    detail = "submission archive valid" if passed else "; ".join(failures[:10])
    return GateResult(name=name, passed=passed, actual=actual, threshold=threshold, detail=detail)


def _locate_extracted_termproject_root(tmp_root: Path) -> Path | None:
    if (tmp_root / "pickplace" / "env.py").is_file():
        return tmp_root
    if (tmp_root / "termproject" / "pickplace" / "env.py").is_file():
        return tmp_root / "termproject"
    for child in sorted(tmp_root.iterdir()):
        if not child.is_dir():
            continue
        if (child / "pickplace" / "env.py").is_file():
            return child
        if (child / "termproject" / "pickplace" / "env.py").is_file():
            return child / "termproject"
    return None


def check_archive_repro(
    zip_path: Path | str,
    *,
    run: str = "A_front_p25_h1",
    which: str = "final",
    env_exp: str = "config/exp_A_front_v2_eval_nominal.yaml",
    seeds: Sequence[int] = tuple(range(10)),
    python_exe: str | None = None,
    timeout_s: int = 180,
) -> GateResult:
    """Extract submission archive into an isolated directory and re-run nominal evaluation."""
    name = "G_ARCHIVE_REPRO"
    zp = Path(zip_path)
    seed_list = [int(s) for s in seeds]
    threshold = {
        "episodes": len(seed_list),
        "successes": len(seed_list),
        "oneshot": len(seed_list),
        "min_margin_mm_gt": 0.0,
        "max_sim_time_s_le": 30.0,
    }
    if not zp.is_file():
        return GateResult(name, False, {"exists": False}, threshold, f"archive not found: {zp}")
    if not zipfile.is_zipfile(zp):
        return GateResult(name, False, {"valid_zip": False}, threshold, f"not a valid zip archive: {zp}")

    py = python_exe or sys.executable
    with tempfile.TemporaryDirectory() as tmp:
        tmp_root = Path(tmp)
        with zipfile.ZipFile(zp, "r") as zf:
            for info in zf.infolist():
                if info.is_dir() or info.filename.endswith("/"):
                    continue
                posix_name = info.filename.replace("\\", "/")
                if (
                    not posix_name
                    or posix_name.startswith("/")
                    or ".." in posix_name.split("/")
                    or _COLON_UNSAFE_WIN_RE.match(posix_name)
                ):
                    return GateResult(
                        name,
                        False,
                        {"unsafe_member": info.filename},
                        threshold,
                        f"unsafe archive member path: {info.filename!r}",
                    )
                dest = (tmp_root / posix_name).resolve()
                if tmp_root.resolve() not in dest.parents and dest != tmp_root.resolve():
                    return GateResult(name, False, {"unsafe_member": info.filename}, threshold, "archive path escape")
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(zf.read(info))

        extracted_root = _locate_extracted_termproject_root(tmp_root)
        if extracted_root is None:
            return GateResult(
                name,
                False,
                {"extracted_root": None},
                threshold,
                "could not locate extracted termproject root with pickplace/env.py",
            )

        repro_script = "\n".join(
            [
                "import json, sys, yaml",
                "from pathlib import Path",
                "from pickplace.env import PickPlaceEnv, deep_update",
                "from pickplace.evaluate import load_policy, run_episode",
                "root = Path.cwd()",
                "run_dir = root / 'runs' / sys.argv[1]",
                "which = sys.argv[2]",
                "exp_path = root / sys.argv[3]",
                "seeds = [int(s) for s in sys.argv[4].split(',') if s]",
                "cfg = yaml.safe_load((run_dir / 'run_config.yaml').read_text(encoding='utf-8'))",
                "over = yaml.safe_load(exp_path.read_text(encoding='utf-8')) or {}",
                "cfg = deep_update(cfg, over)",
                "model = load_policy(run_dir / f'policy_{which}.zip', cfg['training']['algorithm'])",
                "env = PickPlaceEnv(config=cfg)",
                "try:",
                "    rows = [run_episode(model, env, s) for s in seeds]",
                "finally:",
                "    env.close()",
                "out = {",
                "    'episodes': len(rows),",
                "    'successes': sum(1 for r in rows if bool(r['success'])),",
                "    'oneshot': sum(1 for r in rows if bool(r['success']) and int(r['drops']) == 0),",
                "    'min_margin_mm': round(min(float(r['final_margin_mm']) for r in rows), 3) if rows else 0.0,",
                "    'max_sim_time_s': round(max(float(r['sim_time_s']) for r in rows), 3) if rows else 0.0,",
                "}",
                "print(json.dumps(out))",
            ]
        )
        env = _single_thread_env({"PYTHONPATH": str(extracted_root)})
        seed_csv = ",".join(str(s) for s in seed_list)
        try:
            proc = subprocess.run(
                [py, "-c", repro_script, run, which, env_exp, seed_csv],
                cwd=extracted_root,
                env=env,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return GateResult(name, False, {"timeout_s": timeout_s}, threshold, f"archive repro timed out ({timeout_s}s)")

        if proc.returncode != 0:
            err_tail = (proc.stderr or proc.stdout).strip().splitlines()[-3:]
            return GateResult(
                name,
                False,
                {"returncode": proc.returncode},
                threshold,
                f"archive repro failed (rc={proc.returncode}): {' | '.join(err_tail)}",
            )

        try:
            last_line = proc.stdout.strip().splitlines()[-1]
            actual = json.loads(last_line)
        except Exception as exc:
            return GateResult(name, False, {"stdout": proc.stdout[-200:]}, threshold, f"invalid repro output: {exc}")

    passed = (
        int(actual.get("episodes", 0)) == len(seed_list)
        and int(actual.get("successes", 0)) == len(seed_list)
        and int(actual.get("oneshot", 0)) == len(seed_list)
        and float(actual.get("min_margin_mm", -1.0)) > 0.0
        and float(actual.get("max_sim_time_s", 999.0)) <= 30.0
    )
    detail = (
        f"clean-room {actual['successes']}/{actual['episodes']}, "
        f"oneshot={actual['oneshot']}, min_margin={actual['min_margin_mm']:.2f} mm"
    )
    return GateResult(name=name, passed=passed, actual=actual, threshold=threshold, detail=detail)


def _decode_pdf_literal(raw: bytes) -> str:
    out = bytearray()
    i = 0
    n = len(raw)
    while i < n:
        b = raw[i]
        if b == 0x5C and i + 1 < n:  # backslash escape
            nxt = raw[i + 1]
            if nxt == ord("n"):
                out.append(0x0A)
                i += 2
                continue
            if nxt == ord("r"):
                out.append(0x0D)
                i += 2
                continue
            if nxt == ord("t"):
                out.append(0x09)
                i += 2
                continue
            if nxt in (ord("("), ord(")"), 0x5C):
                out.append(nxt)
                i += 2
                continue
            if 48 <= nxt <= 55:
                oct_digits = raw[i + 1 : i + 4]
                m = re.match(rb"[0-7]{1,3}", oct_digits)
                if m:
                    out.append(int(m.group(0), 8) & 0xFF)
                    i += 1 + len(m.group(0))
                    continue
        out.append(b)
        i += 1
    buf = bytes(out)
    if buf.startswith(b"\xfe\xff"):
        return buf[2:].decode("utf-16-be", errors="replace")
    try:
        return buf.decode("utf-8")
    except UnicodeDecodeError:
        return buf.decode("latin-1", errors="replace")


def _extract_pdf_text_stdlib(data: bytes) -> str:
    chunks: list[bytes] = [data]
    for m in _PDF_STREAM_RE.finditer(data):
        stream_bytes = m.group(1)
        try:
            chunks.append(zlib.decompress(stream_bytes))
        except zlib.error:
            chunks.append(stream_bytes)

    texts: list[str] = []
    for chunk in chunks:
        for lit in _PDF_LITERAL_RE.finditer(chunk):
            decoded = _decode_pdf_literal(lit.group(1)).strip()
            if decoded:
                texts.append(decoded)
    return "\n".join(texts)


def _extract_pdf_info(rpath: Path, data: bytes, report_source_path: Path | str | None) -> tuple[int, str, str, list[str]]:
    errors: list[str] = []
    page_count = len(_PDF_PAGE_RE.findall(data))

    try:
        import pypdf  # type: ignore[import-not-found]

        reader = pypdf.PdfReader(io.BytesIO(data))
        page_count = len(reader.pages)
        txt = "\n".join((p.extract_text() or "") for p in reader.pages)
        if len(txt.strip()) >= 40:
            return page_count, txt, "pypdf", errors
    except ImportError:
        pass
    except Exception as exc:
        errors.append(f"pypdf error: {exc}")

    pdftotext = shutil.which("pdftotext")
    if pdftotext:
        proc = subprocess.run(
            [pdftotext, str(rpath), "-"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        if proc.returncode == 0 and len(proc.stdout.strip()) >= 40:
            return page_count, proc.stdout, "pdftotext", errors

    if report_source_path is not None:
        spath = Path(report_source_path)
        if not spath.is_file():
            errors.append(f"missing report source: {spath}")
            return page_count, "", "report_source_missing", errors
        return page_count, spath.read_text(encoding="utf-8", errors="replace"), "report_source", errors

    stdlib_txt = _extract_pdf_text_stdlib(data)
    return page_count, stdlib_txt, "pdf_stdlib", errors


def check_submission_report(
    report_path: Path | str | None,
    *,
    report_source_path: Path | str | None = None,
    nominal_rows: Sequence[dict[str, Any]] | None = None,
    min_bytes: int = 256,
) -> GateResult:
    """Validate final PDF report structure, mandatory 5 sections, seed numbers, and hygiene."""
    name = "G_REPORT"
    threshold = {
        "required_sections": [
            "Task_and_Impl",
            "Simulation_Results",
            "Comparative_Experiment",
            "Troubleshooting_Analysis",
            "Team_Contributions",
        ],
        "min_pages": 1,
        "min_bytes": min_bytes,
    }
    if report_path is None:
        return GateResult(name, False, {"exists": False}, threshold, "missing report PDF (--report not provided)")

    rpath = Path(report_path)
    if not rpath.is_file():
        return GateResult(name, False, {"exists": False, "path": str(rpath)}, threshold, f"missing report PDF: {rpath}")

    data = rpath.read_bytes()
    failures: list[str] = []
    if len(data) < min_bytes:
        failures.append(f"PDF size {len(data)} < {min_bytes} bytes")
    if not data.startswith(b"%PDF-"):
        failures.append("missing %PDF- header")
    if b"%%EOF" not in data[-2048:]:
        failures.append("missing %%EOF trailer")

    page_count, text, text_source, extract_errors = _extract_pdf_info(rpath, data, report_source_path)
    failures.extend(extract_errors)
    if page_count < 1:
        failures.append(f"page_count={page_count} < 1")

    stripped = text.strip()
    sections_ok: dict[str, bool] = {}
    if len(stripped) < 40:
        if not extract_errors:
            failures.append("PDF text not extractable without pypdf/pdftotext; pass --report-source <report.md>")
    else:
        lower = text.lower()
        sec1 = ("task" in lower or "구현" in text) and (
            sum(1 for kw in ("관측", "action", "reward", "실물") if kw in lower) >= 2
        )
        all_seeds_present = all(re.search(rf"(?<![0-9]){s}(?![0-9])", text) for s in range(10))
        if nominal_rows is not None:
            n_ep = len(nominal_rows)
            n_succ = sum(1 for r in nominal_rows if bool(r.get("success")))
            ratio_tok = f"{n_succ}/{n_ep}"
            ratio_ok = bool(re.search(rf"(?<![0-9]){re.escape(ratio_tok)}(?![0-9])", text))
            if not ratio_ok:
                failures.append(f"simulation ratio mismatch (expected {ratio_tok!r} in report)")
            sec2 = ("시뮬레이션" in text or "simulation" in lower) and ("seed" in lower) and ratio_ok and (
                all_seeds_present or ratio_ok
            )
        else:
            ratio_ok = bool(re.search(r"(?<![0-9])(?:8|9|10)/10(?![0-9])", text))
            sec2 = ("시뮬레이션" in text or "simulation" in lower) and ("seed" in lower) and (
                all_seeds_present or ratio_ok
            )

        sec3 = any(kw in lower for kw in ("비교실험", "비교 실험", "ablation", "baseline"))
        sec4 = any(kw in text for kw in ("문제 해결", "원인", "한계", "트러블슈팅"))
        sec5 = any(kw in text for kw in ("팀원별 기여", "기여표", "담당 역할", "역할 분담"))

        sections_ok = {
            "Task_and_Impl": sec1,
            "Simulation_Results": sec2,
            "Comparative_Experiment": sec3,
            "Troubleshooting_Analysis": sec4,
            "Team_Contributions": sec5,
        }
        missing_secs = [k for k, v in sections_ok.items() if not v]
        if missing_secs:
            failures.append(f"missing/incomplete report sections: {missing_secs}")

        hygiene_hits = _scan_text_hygiene(text, ".md")
        if hygiene_hits:
            failures.append(f"report hygiene violation: {', '.join(hygiene_hits)}")
        todo_hit = _TODO_PLACEHOLDER_RE.search(text)
        if todo_hit:
            failures.append(f"unfinished placeholder in report: {todo_hit.group(0)!r}")

    passed = len(failures) == 0
    actual = {
        "path": str(rpath),
        "bytes": len(data),
        "page_count": page_count,
        "text_source": text_source,
        "text_chars": len(stripped),
        "sections": sections_ok,
    }
    detail = f"report PDF valid ({page_count} pages, src={text_source})" if passed else "; ".join(failures)
    return GateResult(name=name, passed=passed, actual=actual, threshold=threshold, detail=detail)


def check_determinism(
    run: str = "A_front_p25_h1",
    which: str = "final",
    seed: int = 0,
) -> GateResult:
    """Verify exact single-threaded repeatability across repeated nominal and faulted runs."""
    name = "G_DETERMINISM"
    threshold = {"exact_repeat_match": True, "seed": int(seed)}

    import yaml
    from pickplace.env import PickPlaceEnv, deep_update
    from pickplace.evaluate import load_policy, run_episode as eval_run_episode
    from tools.dod_checks_sim import TRIAL4_START, build_13_conditions, configure_deterministic_runtime
    import tools.sim_faults as sf

    configure_deterministic_runtime()
    run_dir = TERMPROJECT_ROOT / "runs" / run
    cfg = yaml.safe_load((run_dir / "run_config.yaml").read_text(encoding="utf-8"))
    exp_over = yaml.safe_load((TERMPROJECT_ROOT / "config/exp_A_front_v2_eval_nominal.yaml").read_text(encoding="utf-8")) or {}
    cfg = deep_update(cfg, exp_over)
    model = load_policy(run_dir / f"policy_{which}.zip", cfg["training"]["algorithm"])

    def _run_nom() -> dict[str, Any]:
        env = PickPlaceEnv(config=cfg)
        try:
            r = eval_run_episode(model, env, int(seed))
        finally:
            env.close()
        return {
            "success": bool(r["success"]),
            "end_reason": str(r["end_reason"]),
            "steps": int(r["steps"]),
            "sim_time_s": float(r["sim_time_s"]),
            "final_margin_mm": float(r["final_margin_mm"]),
        }

    day1_par_faults = build_13_conditions()["day1_planA_par"]

    def _run_flt() -> dict[str, Any]:
        r = sf.run_episode(
            run=run,
            faults=day1_par_faults,
            start=TRIAL4_START,
            seed=int(seed),
            which=which,
            use_recovery=True,
        )
        return {
            "success": bool(r["success"]),
            "end_reason": str(r["end_reason"]),
            "sim_time_s": float(r["sim_time_s"]),
            "final_margin_mm": float(r["final_margin_mm"]),
        }

    nom1, nom2 = _run_nom(), _run_nom()
    flt1, flt2 = _run_flt(), _run_flt()
    nom_match = nom1 == nom2
    flt_match = flt1 == flt2
    passed = nom_match and flt_match
    actual = {
        "seed": int(seed),
        "nominal_match": nom_match,
        "faulted_match": flt_match,
        "nominal": nom1,
        "faulted": flt1,
    }
    detail = "exact repeat match (nominal & day1_planA_par)" if passed else (
        f"repeat mismatch: nom={nom1} vs {nom2}, flt={flt1} vs {flt2}"
    )
    return GateResult(name=name, passed=passed, actual=actual, threshold=threshold, detail=detail)
