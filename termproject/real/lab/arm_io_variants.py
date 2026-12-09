"""T1 실습용 arm_io 설정 변형 생성기 (joints.yaml 원본에서 키만 덮어쓴 사본).

단일 출처: 변형은 이 파일의 VARIANTS 표뿐이다. joints.yaml 원본은 고치지 않고, 사본을 손으로 편집해 두지도 않는다.
사본은 원본 텍스트에서 해당 키의 값만 바꾼다(주석·순서 보존) → `diff 원본 사본` 이 덮어쓴 키 줄만 보여 준다.

의존성: 표준 라이브러리 + PyYAML 뿐 (Jetson 에서도 그대로 돈다: `python3 - < arm_io_variants.py` 가능).

실행 (termproject/ 에서):
  python3 real/lab/arm_io_variants.py                       # 원본 = jetson_ws/.../config/joints.yaml, 출력 ~/arm_io_lab/
  python3 real/lab/arm_io_variants.py --src <joints.yaml> --out-dir ~/arm_io_lab
  python3 real/lab/arm_io_variants.py --selftest
Jetson 적용: ARM_IO_CONFIG=~/arm_io_lab/joints_<tag>.yaml ros2 run termproject_hw arm_io   (롤백: 변수 없이 재시작)
"""
from __future__ import annotations

import argparse
import copy
import difflib
import hashlib
import re
import sys
from pathlib import Path

import yaml

# termproject/ (stdin 으로 실행하면 __file__ 이 없다 → 그때는 --src 를 반드시 준다)
ROOT = Path(globals().get("__file__", "./real/lab/x.py")).resolve().parents[2]
DEFAULT_SRC = ROOT / "jetson_ws/src/termproject_hw/config/joints.yaml"
DEFAULT_OUT = Path("~/arm_io_lab")

# tag → (덮어쓸 키(점 경로) → 값, 설명). base = 현재 설정(사본은 원본과 같음, 비교 기준).
# 값 의미: write_speed = 서보 목표 속도 [step/s] (4096 step/rev → 550 ≈ 0.84 rad/s, joints.yaml 주석),
#          write_acceleration = 서보 가속도 레지스터 0~254 (load_joint_config 가 클램프). 단위·0 의 뜻은 저장소에
#          근거 없음 → 미확인 (흔히 인용되는 Feetech STS 사양은 1 = 100 step/s², 0 = 가속 제한 없음; D5 로 확인).
VARIANTS: dict[str, tuple[dict, str]] = {
    "base":  ({}, "현재 Jetson 설정 (control_hz 50, write_speed 550, write_acceleration 12)"),
    "a30":   ({"feetech.write_acceleration": 30}, "가속도 30 (12/07 값), 속도 550"),
    "a0":    ({"feetech.write_acceleration": 0}, "가속도 0 (최대 가속으로 추정, 미확인), 속도 550"),
    "s1500": ({"feetech.write_speed": 1500}, "속도 1500 step/s (≈2.3 rad/s), 가속도 12"),
    "hz100": ({"control_hz": 100.0}, "D4: control_hz 100 (틱 10 ms), 서보 설정 현행"),
    # 12/07 실측 당시 설정 (servo_identify.JETSON_1207 과 같은 값). 옛 로그 재생 전용 — 실물에 배포하지 않는다.
    "c1207": ({"control_hz": 30.0, "feetech.write_speed": 3000, "feetech.write_acceleration": 30},
              "12/07 설정 30 Hz, 3000, 30 (오프라인 재생 전용)"),
}
OFFLINE_ONLY = {"c1207"}
LAB_TAGS = [t for t in VARIANTS if t not in OFFLINE_ONLY]


def _fmt(v) -> str:
    return yaml.safe_dump(v, default_flow_style=True).strip().removesuffix("...").strip()


def override_text(text: str, overrides: dict) -> str:
    """원본 텍스트에서 점 경로 키의 값만 바꾼다 (최대 2단계: top 또는 block.key). 못 찾으면 KeyError."""
    lines = text.splitlines(keepends=True)
    for dotted, value in overrides.items():
        parts = dotted.split(".")
        if len(parts) == 1:
            lo, hi, indent = 0, len(lines), ""
        elif len(parts) == 2:
            head = [i for i, ln in enumerate(lines) if re.match(rf"^{re.escape(parts[0])}:\s*(#.*)?$", ln)]
            if len(head) != 1:
                raise KeyError(f"블록 '{parts[0]}' 을 정확히 하나 찾지 못함")
            lo = head[0] + 1
            hi = next((i for i in range(lo, len(lines))
                       if lines[i].strip() and not lines[i][0].isspace() and not lines[i].startswith("#")), len(lines))
            indent = r"\s+"
        else:
            raise KeyError(f"지원하지 않는 키 깊이: {dotted}")
        pat = re.compile(rf"^({indent}{re.escape(parts[-1])}:[ \t]*)([^#\r\n]*?)([ \t]*#[^\r\n]*)?(\r?\n)?$")
        hits = [i for i in range(lo, hi) if pat.match(lines[i]) and (indent or not lines[i][0].isspace())]
        if len(hits) != 1:
            raise KeyError(f"키 '{dotted}' 를 정확히 하나 찾지 못함 ({len(hits)}개)")
        m = pat.match(lines[hits[0]])
        lines[hits[0]] = f"{m.group(1)}{_fmt(value)}{m.group(3) or ''}{m.group(4) or ''}"
    return "".join(lines)


def apply_dict(raw: dict, overrides: dict) -> dict:
    out = copy.deepcopy(raw)
    for dotted, value in overrides.items():
        node = out
        *path, last = dotted.split(".")
        for p in path:
            node = node[p]
        node[last] = value
    return out


def verify_copy(src_text: str, dst_text: str, overrides: dict) -> list[str]:
    """사본 검증: (1) YAML 의미가 원본+덮어쓰기와 같음 (2) 바뀐 줄 수 = 덮어쓴 키 수 (3) 가능하면 arm_io 로더 값.
    반환: 바뀐 줄 diff (사람이 보는 증거)."""
    want = apply_dict(yaml.safe_load(src_text), overrides)
    got = yaml.safe_load(dst_text)
    if got != want:
        raise AssertionError("사본 YAML 이 원본+덮어쓰기와 다르다")
    diff = [d for d in difflib.unified_diff(src_text.splitlines(), dst_text.splitlines(), lineterm="", n=0)
            if d[:1] in "+-" and not d.startswith(("+++", "---"))]
    changed = sum(1 for d in diff if d.startswith("+"))
    if changed != len([k for k, v in overrides.items() if _get(yaml.safe_load(src_text), k) != v]):
        raise AssertionError(f"바뀐 줄 수 {changed} != 실제로 값이 바뀐 키 수")
    return diff


def _get(raw: dict, dotted: str):
    node = raw
    for p in dotted.split("."):
        node = node[p]
    return node


def check_loader(path: Path, overrides: dict) -> str:
    """PC 저장소에서 돌 때: arm_io 가 쓰는 load_joint_config 로 읽어 클램프 없이 값이 들어가는지 확인."""
    sys.path.insert(0, str(ROOT / "jetson_ws/src/termproject_hw"))
    try:
        from termproject_hw.hardware_interface import load_joint_config
    except Exception as exc:              # Jetson 단독 실행 등
        return f"loader 확인 생략 ({type(exc).__name__})"
    cfg = load_joint_config(str(path))
    vals = {"control_hz": cfg.control_hz, "feetech.write_speed": cfg.write_speed,
            "feetech.write_acceleration": cfg.write_acceleration}
    for k, v in overrides.items():
        if float(vals[k]) != float(v):
            raise AssertionError(f"{path.name}: load_joint_config {k}={vals[k]} != {v} (클램프?)")
    return (f"loader: control_hz={cfg.control_hz:g} write_speed={cfg.write_speed} "
            f"write_acceleration={cfg.write_acceleration}")


def variant_text(tag: str, src: Path = DEFAULT_SRC) -> str:
    """변형 사본 텍스트 (원본 줄끝 보존). 측정기가 CSV 옆에 그때 쓴 사본을 남길 때도 이것을 쓴다."""
    src_text = src.read_bytes().decode("utf-8")
    dst_text = override_text(src_text, VARIANTS[tag][0])
    verify_copy(src_text, dst_text, VARIANTS[tag][0])
    return dst_text


def generate(src: Path, out_dir: Path, tags=None, quiet: bool = False) -> dict:
    raw_bytes = src.read_bytes()
    src_text = raw_bytes.decode("utf-8")              # 줄끝(CRLF/LF) 그대로 보존 → 사본 diff 가 키 줄뿐
    sha = hashlib.sha256(raw_bytes).hexdigest()
    sha_lf = hashlib.sha256(raw_bytes.replace(b"\r\n", b"\n")).hexdigest()
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {"source": str(src), "source_sha256": sha, "source_sha256_lf": sha_lf, "variants": {}}
    for tag in (tags or LAB_TAGS):
        overrides, desc = VARIANTS[tag]
        dst_text = override_text(src_text, overrides)
        diff = verify_copy(src_text, dst_text, overrides)
        dst = out_dir / f"joints_{tag}.yaml"
        dst.write_bytes(dst_text.encode("utf-8"))
        loader = check_loader(dst, overrides)
        manifest["variants"][tag] = {"file": dst.name, "overrides": overrides, "desc": desc}
        if not quiet:
            print(f"[{tag}] {dst}  ({desc})")
            for d in diff or ["  (원본과 동일)"]:
                print(f"    {d}")
            print(f"    {loader}")
    (out_dir / "manifest.yaml").write_text(yaml.safe_dump(manifest, sort_keys=False, allow_unicode=True),
                                           encoding="utf-8")
    if not quiet:
        print(f"source sha256 {sha} (LF 정규화 {sha_lf}) — Jetson 원본과 같은지: README '사본 배포' 참고")
    return manifest


def jetson_from_raw(raw: dict, source: str) -> dict:
    """joints 설정 dict → 재생용 Jetson 경로 값 (servo_identify Segment.jetson 형식)."""
    names = raw["joint_names"]
    return {"control_hz": float(raw["control_hz"]),
            "max_vel_rad_s": [float(raw["max_vel_rad_s"][n]) for n in names],
            "write_speed": int(raw["feetech"]["write_speed"]),
            "write_acc": int(raw["feetech"]["write_acceleration"]),
            "source": source}


def jetson_for_variant(tag: str, src: Path = DEFAULT_SRC) -> dict:
    """D5 분석용: 변형 사본의 Jetson 경로 값."""
    raw = apply_dict(yaml.safe_load(src.read_text(encoding="utf-8")), VARIANTS[tag][0])
    return jetson_from_raw(raw, f"{src.name} + 변형 {tag} {VARIANTS[tag][0]}")


def jetson_from_file(path: Path) -> dict:
    """CSV 옆에 남긴 joints 사본(<csv stem>.joints.yaml) → Jetson 경로 값."""
    return jetson_from_raw(yaml.safe_load(Path(path).read_text(encoding="utf-8")), str(Path(path).name))


def selftest() -> int:
    import tempfile
    sample = ("a: 1\ncontrol_hz: 50.0   # 주석\nfeetech:\n  model: STS3215\n  # 설명\n  write_speed: 550\n"
              "  write_acceleration: 12\nother:\n  write_speed: 7\n")
    out = override_text(sample, {"feetech.write_speed": 1500, "control_hz": 100.0})
    assert "  write_speed: 1500\n" in out and "  write_speed: 7\n" in out, out
    assert "control_hz: 100.0   # 주석\n" in out, out
    assert len(verify_copy(sample, out, {"feetech.write_speed": 1500, "control_hz": 100.0})) == 4
    try:
        override_text(sample, {"feetech.missing": 1})
        raise AssertionError("missing key must fail")
    except KeyError:
        pass
    with tempfile.TemporaryDirectory() as td:
        man = generate(DEFAULT_SRC, Path(td), quiet=True)
        assert set(man["variants"]) == set(LAB_TAGS)
        assert (Path(td) / "joints_base.yaml").read_bytes() == DEFAULT_SRC.read_bytes()
    assert jetson_for_variant("hz100")["control_hz"] == 100.0
    assert jetson_for_variant("a0")["write_acc"] == 0
    j = jetson_for_variant("c1207")
    assert (j["control_hz"], j["write_speed"], j["write_acc"]) == (30.0, 3000, 30)
    assert "write_speed: 3000" in variant_text("c1207")
    print("arm_io_variants selftest OK")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--src", default=str(DEFAULT_SRC), help="원본 joints.yaml")
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT), help="사본 출력 디렉터리 (기본 ~/arm_io_lab)")
    ap.add_argument("--tags", nargs="*", choices=list(VARIANTS), default=None,
                    help=f"기본 = 실습 변형 {LAB_TAGS} (c1207 은 오프라인 재생용, 명시해야 생성)")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    generate(Path(a.src).expanduser(), Path(a.out_dir).expanduser(), a.tags)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
