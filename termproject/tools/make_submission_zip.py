"""Deterministic clean-room submission ZIP builder for SO-101 Pick-and-Place.

Usage:
    python -m tools.make_submission_zip --out submission.zip [--verify]
    python -m tools.make_submission_zip --out submission.zip --include-video videos/final_sim_10trials.mp4 --verify
"""
from __future__ import annotations

import argparse
import os
import sys
import zipfile
from pathlib import Path
from typing import Sequence

TERMPROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(TERMPROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(TERMPROJECT_ROOT))

from tools.dod_checks_deliverable import (  # noqa: E402
    check_archive_repro,
    check_submission_archive,
    sha256_file,
)
from tools.dod_checks_static import (  # noqa: E402
    _ARCHIVE_TEXT_EXTS,
    _FORBIDDEN_ARCHIVE_PATTERNS,
    _HOME_PREFIX_RE,
    _WIN_USERS_RE,
)

FIXED_ZIP_DATE_TIME: tuple[int, int, int, int, int, int] = (2026, 12, 21, 0, 0, 0)
_ALLOWED_MODEL_EXTS = {".xml", ".stl", ".png", ".obj"}
_JETSON_SKIP_DIRS = {"build", "install", "log", "__pycache__"}
_ALLOWED_TOOL_NAMES = (
    "__init__.py",
    "check_runner_parity.py",
    "check_front_gate.py",
    "make_r1_configs.py",
    "inspect_real_trial.py",
    "cube_place_guide.py",
    "scripted_check.py",
    "sim_faults.py",
    "sim_fault_matrix.py",
    "servo_models.py",
    "verify_dod.py",
    "dod_checks_static.py",
    "dod_checks_sim.py",
    "dod_checks_deliverable.py",
    "make_submission_zip.py",
)


def _is_forbidden_rel(rel_posix: str) -> str | None:
    for label, pat in _FORBIDDEN_ARCHIVE_PATTERNS:
        if pat.search(rel_posix):
            return label
    if _HOME_PREFIX_RE.search(rel_posix) or _WIN_USERS_RE.search(rel_posix):
        return "personal_path_in_name"
    return None


def collect_submission_entries(
    termproject_root: Path | str | None = None,
    *,
    run: str = "A_front_p25_h1",
    which: str = "final",
    include_video: Path | str | None = None,
) -> list[tuple[str, Path]]:
    """Collect sorted (archive_member_posix, source_path) pairs from the strict allowlist."""
    root = Path(termproject_root) if termproject_root is not None else TERMPROJECT_ROOT
    collected: dict[str, Path] = {}

    def add_file(rel_posix: str, src: Path) -> None:
        if not src.is_file():
            raise FileNotFoundError(f"required allowlist source missing: {src}")
        bad = _is_forbidden_rel(rel_posix)
        if bad is not None:
            raise ValueError(f"forbidden path ({bad}) in allowlist: {rel_posix}")
        collected[f"termproject/{rel_posix}"] = src

    for top_rel in ("README.md", "requirements.txt", "pc_env.sh"):
        add_file(top_rel, root / top_rel)

    add_file("config/task.yaml", root / "config/task.yaml")
    for exp_file in sorted((root / "config").glob("exp_*.yaml")):
        add_file(f"config/{exp_file.name}", exp_file)

    models_dir = root / "models"
    for fpath in sorted(models_dir.rglob("*")):
        if fpath.is_file() and fpath.suffix.lower() in _ALLOWED_MODEL_EXTS:
            rel = fpath.relative_to(root).as_posix()
            add_file(rel, fpath)

    for py_file in sorted((root / "pickplace").glob("*.py")):
        add_file(f"pickplace/{py_file.name}", py_file)

    for py_file in sorted((root / "real").glob("*.py")):
        add_file(f"real/{py_file.name}", py_file)
    for model_rel in ("real/models/cube_obb.pt", "real/models/README.md"):
        add_file(model_rel, root / model_rel)
    for cfg_file in sorted((root / "real/config").glob("*.yaml")):
        add_file(f"real/config/{cfg_file.name}", cfg_file)
    for r1_file in sorted((root / "real/config/r1").glob("*.yaml")):
        add_file(f"real/config/r1/{r1_file.name}", r1_file)

    jetson_dir = root / "jetson_ws"
    for j_rel in ("jetson_ws/jetson_env.sh", "jetson_ws/fastdds_lan.xml"):
        j_path = root / j_rel
        if j_path.is_file():
            add_file(j_rel, j_path)
    j_src = jetson_dir / "src"
    if j_src.is_dir():
        for cur_root, dirs, files in os.walk(j_src):
            dirs[:] = sorted(d for d in dirs if d not in _JETSON_SKIP_DIRS)
            for fname in sorted(files):
                if fname.endswith(".pyc") or fname.startswith(".env"):
                    continue
                fpath = Path(cur_root) / fname
                rel = fpath.relative_to(root).as_posix()
                add_file(rel, fpath)

    run_dir = root / "runs" / run
    add_file(f"runs/{run}/policy_{which}.zip", run_dir / f"policy_{which}.zip")
    add_file(f"runs/{run}/run_config.yaml", run_dir / "run_config.yaml")
    eval_sub_dir = run_dir / "eval_submission_check_1214"
    if eval_sub_dir.is_dir():
        for ef in sorted(eval_sub_dir.iterdir()):
            if ef.is_file():
                add_file(f"runs/{run}/eval_submission_check_1214/{ef.name}", ef)

    for tool_name in _ALLOWED_TOOL_NAMES:
        t_path = root / "tools" / tool_name
        if t_path.is_file():
            add_file(f"tools/{tool_name}", t_path)

    baseline_path = root / "reports/dod/baseline_2295861.json"
    if baseline_path.is_file():
        add_file("reports/dod/baseline_2295861.json", baseline_path)

    if include_video is not None:
        vpath = Path(include_video)
        if not vpath.is_file():
            raise FileNotFoundError(f"included video not found: {vpath}")
        add_file("videos/final_sim_10trials.mp4", vpath)

    return sorted(collected.items(), key=lambda kv: kv[0])


def build_submission_zip(
    out_path: Path | str,
    *,
    termproject_root: Path | str | None = None,
    run: str = "A_front_p25_h1",
    which: str = "final",
    include_video: Path | str | None = None,
) -> dict[str, object]:
    """Build a deterministic clean submission zip and return build metadata."""
    entries = collect_submission_entries(
        termproject_root=termproject_root,
        run=run,
        which=which,
        include_video=include_video,
    )
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = out.with_suffix(out.suffix + ".tmp")

    with zipfile.ZipFile(tmp_out, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for arcname, src in entries:
            data = src.read_bytes()
            if Path(arcname).suffix.lower() in _ARCHIVE_TEXT_EXTS:
                text = data.decode("utf-8", errors="replace")
                if _HOME_PREFIX_RE.search(text) or _WIN_USERS_RE.search(text):
                    raise ValueError(f"personal path detected inside {arcname}")
            zi = zipfile.ZipInfo(filename=arcname, date_time=FIXED_ZIP_DATE_TIME)
            zi.compress_type = zipfile.ZIP_DEFLATED
            mode = 0o100755 if arcname.endswith(".sh") else 0o100644
            zi.external_attr = mode << 16
            zf.writestr(zi, data)

    tmp_out.replace(out)
    digest = sha256_file(out)
    size_bytes = out.stat().st_size
    return {
        "path": str(out),
        "file_count": len(entries),
        "size_bytes": size_bytes,
        "size_mb": round(size_bytes / (1024.0 * 1024.0), 3),
        "sha256": digest,
    }


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for building and optionally verifying a clean submission zip."""
    ap = argparse.ArgumentParser(description="Build deterministic clean submission ZIP.")
    ap.add_argument("--out", required=True, help="Output zip path.")
    ap.add_argument("--run", default="A_front_p25_h1", help="Policy run directory under runs/.")
    ap.add_argument("--which", default="final", choices=["best", "final"], help="Policy checkpoint.")
    ap.add_argument("--include-video", default=None, help="Optional video MP4 to embed as videos/final_sim_10trials.mp4.")
    ap.add_argument("--verify", action="store_true", help="Run G_ARCHIVE and G_ARCHIVE_REPRO after creation.")
    args = ap.parse_args(argv)

    meta = build_submission_zip(
        args.out,
        run=args.run,
        which=args.which,
        include_video=args.include_video,
    )
    print(
        f"[Archive] {meta['path']}  files={meta['file_count']}  "
        f"size={meta['size_mb']:.2f} MB  sha256={meta['sha256']}"
    )

    if args.verify:
        g_arch = check_submission_archive(args.out)
        print(f"[{g_arch.name}] {'PASS' if g_arch.passed else 'FAIL'}: {g_arch.detail}")
        if not g_arch.passed:
            return 1
        g_repro = check_archive_repro(args.out, run=args.run, which=args.which)
        print(f"[{g_repro.name}] {'PASS' if g_repro.passed else 'FAIL'}: {g_repro.detail}")
        if not g_repro.passed:
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
