"""servo_fit.yaml → Jetson joints.yaml `deadband_comp` band 블록 생성기 (T2a, W12 band 역보상 실물 배포용).

단일 출처: 띠·τ 수치는 `real/config/servo_fit.yaml`(또는 --fit 로 준 재피팅 결과)에서만 읽는다.
규칙은 시뮬 평가와 같은 함수(`tools.sim_faults.measured_band / measured_lead`)를 그대로 불러 쓴다(복사 없음):
  - band_lo/hi = 채택 모델의 **측정 관절**만, 미측정 관절·그리퍼 = 0 (모르는 띠는 보상하지 않음)
  - lead_s     = 측정 관절의 resp_tau_s (`--lead tau`, 기본) | lag_s + resp_tau_s (`--lead lag_tau`) | 0 (`--lead none`)
                 wrist_roll = 0 (front 계약: 접근 중 roll 고정)

출력은 원본 joints.yaml 전체 사본에 deadband_comp 블록만 band 로 덮어쓴 파일이다. 원본은 고치지 않는다(기본 off 유지).
Jetson 에서는 `ARM_IO_CONFIG=<사본> ros2 run termproject_hw arm_io` 로만 켠다. 절차: reports/band_comp/SAFETY.md.
단일 소유자: band 를 켠 회차는 러너 `trim_ki: 0` (같은 띠의 이중 보상 금지).

  python -m tools.make_band_comp --out /tmp/joints_band.yaml                        # 현재 servo_fit.yaml
  python -m tools.make_band_comp --fit reports/x/servo_fit.yaml --control-hz 100 --out /tmp/joints_band.yaml
"""
from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path
from typing import Any, Optional

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

HW_PKG_ROOT = ROOT / "jetson_ws" / "src" / "termproject_hw"
JOINTS_YAML_PATH = HW_PKG_ROOT / "config" / "joints.yaml"
LEAD_KINDS = ("tau", "lag_tau", "none")
DEFAULT_REV_EPS_RAD = 0.005     # W12 평가값 (rev=0.005); 원본 블록의 rev_eps 0.01 은 adaptive 용
DEFAULT_BAND_FRAC = 1.0
UNMEASURED_ARM_JOINTS_CRITICAL = ("shoulder_pan", "wrist_flex")   # W12: 미측정이면 측정 관절만 보상 = 0/10


def _src(fit_path: Optional[str | Path]) -> str:
    """measured_band/measured_lead 의 source 인자. None = 기본 servo_fit.yaml. measured_lead 가 ':' 로 종류를 가르므로
    경로에 ':' 가 있으면 거부한다(Windows 드라이브 경로 → WSL/상대 경로로 줄 것)."""
    if fit_path is None:
        return "servo_fit"
    s = Path(fit_path).as_posix()
    if ":" in s:
        raise ValueError(f"fit path must not contain ':' (measured_lead source syntax): {s}")
    return s


def fit_values(fit_path: Optional[str | Path] = None, lead: str = "tau") -> dict[str, Any]:
    """servo_fit 의 joints 순서로 (band_lo, band_hi, lead_s, measured). sim_faults 규칙 그대로."""
    from tools.servo_models import load_servo_fit
    from tools.sim_faults import measured_band, measured_lead
    if lead not in LEAD_KINDS:
        raise ValueError(f"lead must be one of {LEAD_KINDS}, got {lead!r}")
    src = _src(fit_path)
    fit = load_servo_fit(None if fit_path is None else fit_path)
    lo, hi = measured_band(src)
    if lead == "none":
        ld = [0.0] * len(lo)
    else:
        ld = measured_lead(src + (":tau" if lead == "tau" else ""))
    return {"joints": list(fit["joints"]), "measured": [bool(m) for m in fit["measured"]],
            "band_lo_rad": [float(v) for v in lo], "band_hi_rad": [float(v) for v in hi],
            "lead_s": [float(v) for v in ld], "adopted": fit.get("adopted"), "fitted_on": fit.get("fitted_on"),
            "sources": fit.get("sources", {})}


def build_band_block(base_block: Optional[dict], joint_names: list[str], fit_path: Optional[str | Path] = None,
                     lead: str = "tau", band_frac: float = DEFAULT_BAND_FRAC,
                     rev_eps_rad: float = DEFAULT_REV_EPS_RAD) -> dict[str, Any]:
    """원본 deadband_comp 블록(다른 모드 키는 그대로) 위에 band 키를 덮어쓴 블록."""
    v = fit_values(fit_path, lead)
    if sorted(v["joints"]) != sorted(joint_names):
        raise ValueError(f"servo_fit joints {v['joints']} != joints.yaml joint_names {joint_names}")
    idx = {n: i for i, n in enumerate(v["joints"])}
    blk = copy.deepcopy(base_block or {})
    blk["mode"] = "band"
    blk["band_lo_rad"] = {n: v["band_lo_rad"][idx[n]] for n in joint_names}
    blk["band_hi_rad"] = {n: v["band_hi_rad"][idx[n]] for n in joint_names}
    blk["lead_s"] = {n: v["lead_s"][idx[n]] for n in joint_names}
    blk["band_frac"] = float(band_frac)
    blk["rev_eps_rad"] = float(rev_eps_rad)
    return blk


def make_joints_config(out: str | Path, fit_path: Optional[str | Path] = None, joints_yaml: str | Path = JOINTS_YAML_PATH,
                       lead: str = "tau", band_frac: float = DEFAULT_BAND_FRAC, rev_eps_rad: float = DEFAULT_REV_EPS_RAD,
                       control_hz: Optional[float] = None) -> dict[str, Any]:
    """joints.yaml 사본(band 블록 덮어씀)을 out 에 쓰고, 로더로 다시 읽어 검증한 뒤 요약을 돌려준다."""
    joints_yaml, out = Path(joints_yaml), Path(out)
    if out.resolve() == joints_yaml.resolve():
        raise ValueError("refusing to overwrite the source joints.yaml (default must stay off); use another --out")
    raw = yaml.safe_load(joints_yaml.read_text(encoding="utf-8")) or {}
    names = list(raw["joint_names"])
    raw["deadband_comp"] = build_band_block(raw.get("deadband_comp"), names, fit_path, lead, band_frac, rev_eps_rad)
    if control_hz is not None:
        raw["control_hz"] = float(control_hz)
    v = fit_values(fit_path, lead)
    hdr = ("# 자동 생성: python -m tools.make_band_comp (손으로 고치지 말 것). 원본 joints.yaml 사본 + deadband_comp band.\n"
           f"# fit: {Path(fit_path).name if fit_path else 'real/config/servo_fit.yaml'} (fitted_on {v['fitted_on']}, "
           f"adopted {v['adopted']}), lead={lead}, band_frac={band_frac}, rev_eps_rad={rev_eps_rad}, "
           f"control_hz={raw.get('control_hz')}\n"
           "# 켜기: ARM_IO_CONFIG=<이 파일> ros2 run termproject_hw arm_io  (러너 trim_ki 0). 절차: reports/band_comp/SAFETY.md\n")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(hdr + yaml.safe_dump(raw, allow_unicode=True, sort_keys=False), encoding="utf-8")
    # 로더 왕복 검증 (Jetson 이 읽는 것과 같은 함수)
    if str(HW_PKG_ROOT) not in sys.path:
        sys.path.insert(0, str(HW_PKG_ROOT))
    from termproject_hw.hardware_interface import load_joint_config
    jc = load_joint_config(str(out))
    c = jc.deadband_comp
    idx = {n: i for i, n in enumerate(v["joints"])}
    for key in ("band_lo_rad", "band_hi_rad", "lead_s"):
        want = [v[key][idx[n]] for n in jc.joint_names]
        got = list(getattr(c, key))
        if any(abs(a - b) > 1e-12 for a, b in zip(want, got)):
            raise AssertionError(f"loader round-trip mismatch {key}: {got} != {want}")
    if c.mode != "band":
        raise AssertionError(f"loader mode {c.mode!r} != band")
    unmeasured = [n for n in UNMEASURED_ARM_JOINTS_CRITICAL if not v["measured"][idx[n]]]
    return {"out": str(out), "joint_names": list(jc.joint_names), "control_hz": jc.control_hz,
            "band_lo_rad": list(c.band_lo_rad), "band_hi_rad": list(c.band_hi_rad), "lead_s": list(c.lead_s),
            "band_frac": c.band_frac, "rev_eps_rad": c.rev_eps_rad, "measured": v["measured"],
            "unmeasured_critical": unmeasured}


def format_summary(s: dict[str, Any]) -> str:
    lines = [f"[make_band_comp] {s['out']}  control_hz {s['control_hz']}  band_frac {s['band_frac']}  "
             f"rev_eps {s['rev_eps_rad']}",
             f"  {'joint':14s} {'meas':>5s} {'lo':>8s} {'hi':>8s} {'lead_s':>7s}"]
    for j, n in enumerate(s["joint_names"]):
        lines.append(f"  {n:14s} {str(s['measured'][j])[0]:>5s} {s['band_lo_rad'][j]:8.4f} {s['band_hi_rad'][j]:8.4f} "
                     f"{s['lead_s'][j]:7.3f}")
    if s["unmeasured_critical"]:
        lines.append(f"  [경고] 미측정 {s['unmeasured_critical']} → band 0 (W12: 측정 관절만 보상 = r1·r1cmd·v2b 0/10). "
                     "D1 계단(pan·wrist_flex) 후 재피팅 전에는 켜지 말 것.")
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--fit", default=None, help="servo_fit.yaml 경로 (기본 real/config/servo_fit.yaml). ':' 없는 경로")
    ap.add_argument("--joints-yaml", default=str(JOINTS_YAML_PATH), help="사본의 원본 (기본 패키지 config/joints.yaml)")
    ap.add_argument("--out", required=True, help="출력 joints.yaml 사본 경로 (원본 경로 금지)")
    ap.add_argument("--lead", choices=LEAD_KINDS, default="tau", help="속도 앞먹임: tau(기본, W12 최선) | lag_tau | none")
    ap.add_argument("--band-frac", type=float, default=DEFAULT_BAND_FRAC)
    ap.add_argument("--rev-eps", type=float, default=DEFAULT_REV_EPS_RAD)
    ap.add_argument("--control-hz", type=float, default=None, help="사본의 control_hz (D4 통과 시 100). 기본 원본 값")
    a = ap.parse_args(argv)
    s = make_joints_config(a.out, a.fit, a.joints_yaml, a.lead, a.band_frac, a.rev_eps, a.control_hz)
    print(format_summary(s))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
