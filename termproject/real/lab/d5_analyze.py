"""D5 분석: 계단 CSV 들에서 Jetson 설정 변형별 서보 1차 응답 τ·전달 지연 D·유격 띠를 뽑아 비교 표를 낸다.

재사용 (복제 없음):
  - 모델·피팅: tools.servo_identify (simulate_joint 재생기, fit_joint 격자 피팅, 중력 τg) — 재피팅과 같은 계산.
  - 모형 없는 교차 확인: tools.servo_step_test.analyze_step_csv (계단별 t90·지연 표본 수).
다른 점은 두 가지뿐이다.
  1. 변형별 Jetson 경로 값(control_hz 등)을 파일 이름 태그로 찾아 Segment.jetson 에 넣는다
     (servo_identify --refit 은 모든 새 로그를 현재 joints.yaml 로 재생한다 → hz100 로그를 섞으면 틀린다).
  2. 계단 하나(settle+step)를 구간 하나로 잘라 --amps 로 진폭을 맞춘다 (D2 전체 진폭 vs D5 축소 진폭을 같은 조건으로 비교).

실행 (termproject/ 에서, WSL 가능 — ROS 불필요):
  python3 real/lab/d5_analyze.py logs/real/servo_step_D2_base_*.csv logs/real/servo_step_D5_*.csv logs/real/servo_step_D4_*.csv
  python3 real/lab/d5_analyze.py logs/real/servo_step_20261207_*.csv          # 12/07 (태그 없음 → JETSON_1207)
  옵션: --amps 0.03 0.06 (기본; 0.01 등 띠 안 계단은 τ 를 못 정한다) --joints shoulder_lift elbow_flex --model M1 --out reports/servo_fit/d5_table.yaml
"""
from __future__ import annotations

import argparse
import csv
import re
import statistics
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
for p in (str(ROOT), str(Path(__file__).resolve().parent)):
    if p not in sys.path:
        sys.path.insert(0, p)

from arm_io_variants import VARIANTS, jetson_for_variant, jetson_from_file  # noqa: E402
from tools import servo_identify as si  # noqa: E402
from tools.servo_step_test import analyze_step_csv  # noqa: E402

TAG_RE = re.compile(r"^servo_step_(?P<exp>D\d[A-Za-z0-9]*)_(?P<var>[A-Za-z0-9]+)_\d{8}_\d{6}\.csv$")


def variant_of(path: Path, override: str | None = None) -> tuple[str, str, dict]:
    """(exp, variant, jetson dict). 우선순위: --variant > CSV 옆 <stem>.joints.yaml (측정 당시 사본) > 파일 이름 태그
    > 태그 없는 12/07 로그 = c1207 (30 Hz, 3000/30; servo_identify.JETSON_1207 과 같은 값)."""
    m = TAG_RE.match(path.name)
    exp = m["exp"] if m else "-"
    if override:
        return exp, override, jetson_for_variant(override)
    side = path.with_name(path.stem + ".joints.yaml")
    if side.exists():
        return exp, (m["var"] if m else side.name), jetson_from_file(side)
    if m and m["var"] in VARIANTS:
        return exp, m["var"], jetson_for_variant(m["var"])
    if path.name.startswith("servo_step_20261207"):
        jet = jetson_for_variant("c1207")
        ref = si.JETSON_1207
        assert jet["control_hz"] == ref["control_hz"] and jet["max_vel_rad_s"] == ref["max_vel_rad_s"]
        return exp, "c1207", jet
    raise ValueError(f"{path.name}: 재생 설정을 모른다 (태그·<stem>.joints.yaml 없음) → --variant 로 지정")


def load_step_segments(path: Path, jet: dict, joints: list[str], amps: list[float] | None) -> dict[str, list]:
    """계단 하나 = Segment 하나 (settle 행 cmd = q_base, step 행 cmd = q_before+delta). servo_identify.load_step_log 와
    같은 열 해석, 다만 step_id 로 자른다. 반환: 관절 → [Segment]."""
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    by_sid: dict[int, list[dict]] = {}
    for r in rows:
        by_sid.setdefault(int(r["step_id"]), []).append(r)
    out: dict[str, list] = {}
    last_cmd: dict[str, float] = {}                       # 관절별 직전 계단의 마지막 명령 = 램프 상태
    for sid, rr in sorted(by_sid.items()):
        jn = rr[0]["joint"]
        prev_cmd = last_cmd.get(jn)
        last_cmd[jn] = si._f(rr[-1]["cmd_rad"])
        if jn not in joints:
            continue
        nominal = abs(float(rr[0]["delta_rad"]))          # settle 행 delta = 예정 진폭 (클립 전)
        if amps and not any(abs(nominal - a) < 1e-6 for a in amps):
            continue
        j = si.JOINT_NAMES.index(jn)
        t = np.array([si._f(r["t"]) for r in rr])
        q = np.array([[si._f(r[f"q_{n}"]) for n in si.JOINT_NAMES] for r in rr])
        u = q.copy()
        u[:, j] = [si._f(r["cmd_rad"]) for r in rr]
        r0 = q[0].copy()
        # 램프 초기 상태: 직전 계단 명령 (settle 시작 시 Jetson 램프는 아직 그 값에 있다). 첫 계단은 settle 명령.
        r0[j] = u[0, j] if prev_cmd is None else prev_cmd
        out.setdefault(jn, []).append(si.Segment(
            name=f"{path.name}:{sid}", role="step", t=t - t[0], u=u, q=q, joints=[j], jetson=jet, r0=r0,
            meta={"step_id": sid, "amp": nominal}))
    return out


def model_free(path: Path, joints: list[str], amps: list[float] | None) -> dict[str, dict]:
    """analyze_step_csv 계단별 결과 → 관절별 t90 중앙값 [s], 지연 표본 중앙값 (20 Hz 표본 수)."""
    summ = analyze_step_csv(path)
    res = {}
    for jn in joints:
        steps = [s for s in summ["joints"].get(jn, {}).get("steps", [])
                 if s["moved"] and (not amps or any(abs(abs(s["delta_rad"]) - a) < 2e-3 for a in amps))]
        t90 = [s["t90_from_cmd_s"] for s in steps if s.get("t90_from_cmd_s") is not None]
        lag = [s["lag_steps"] for s in steps if s.get("lag_steps") is not None]
        res[jn] = {"t90_med_s": round(statistics.median(t90), 3) if t90 else None,
                   "lag_med_samples": statistics.median(lag) if lag else None, "n_moved": len(steps)}
    return res


def analyze(paths: list[Path], joints: list[str], amps: list[float] | None, model: str,
            override: str | None = None) -> list[dict]:
    gm = si.GravityModel(ROOT / "models" / "robot.xml")
    table = []
    for path in paths:
        exp, var, jet = variant_of(path, override)
        segs_by_joint = load_step_segments(path, jet, joints, amps)
        mf = model_free(path, joints, amps)
        for jn, segs in segs_by_joint.items():
            si.attach_gravity(segs, gm)
            j = si.JOINT_NAMES.index(jn)
            fit = si.fit_joint(segs, j, model)
            p, unc = fit["params"], fit["uncertainty"]
            row = {"file": path.name, "exp": exp, "variant": var, "control_hz": jet["control_hz"],
                   "write_speed": jet.get("write_speed"), "write_acc": jet.get("write_acc"), "joint": jn,
                   "n_steps": len(segs), "D_s": round(p["D"], 3), "tau_s": round(p["tau"], 3),
                   "D_plus_tau_s": round(p["D"] + p["tau"], 3),
                   "tau_range_s": [round(v, 3) for v in unc["tau"]], "D_range_s": [round(v, 3) for v in unc["D"]],
                   "rmse_mrad": round(1000.0 * float(np.sqrt(fit["cost"])), 2)}
            if model == "M1":
                row.update({"band_lo_rad": round(p["lo"], 4), "band_hi_rad": round(p["hi"], 4)})
            row.update(mf.get(jn, {}))
            table.append(row)
    return table


def print_table(table: list[dict]) -> None:
    hdr = (f"{'variant':10s} {'exp':7s} {'hz':>4s} {'spd':>5s} {'acc':>4s} {'joint':13s} {'n':>3s} "
           f"{'D s':>6s} {'tau s':>6s} {'D+tau':>6s} {'tau 10%범위':>13s} {'band lo..hi':>15s} {'rmse':>6s} {'t90':>6s} {'lag':>4s}")
    print(hdr)
    for r in table:
        band = f"{r.get('band_lo_rad', 0):+.3f}..{r.get('band_hi_rad', 0):+.3f}" if "band_lo_rad" in r else "-"
        t90 = f"{r['t90_med_s']:.3f}" if r.get("t90_med_s") is not None else "-"
        lag = f"{r['lag_med_samples']:g}" if r.get("lag_med_samples") is not None else "-"
        print(f"{r['variant']:10s} {r['exp']:7s} {r['control_hz']:4.0f} {str(r['write_speed']):>5s} "
              f"{str(r['write_acc']):>4s} {r['joint']:13s} {r['n_steps']:3d} {r['D_s']:6.3f} {r['tau_s']:6.3f} {r['D_plus_tau_s']:6.3f} "
              f"{r['tau_range_s'][0]:5.2f}..{r['tau_range_s'][1]:5.2f} {band:>15s} {r['rmse_mrad']:6.2f} {t90:>6s} {lag:>4s}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("csv", nargs="+")
    ap.add_argument("--amps", type=float, nargs="*", default=[0.03, 0.06],
                    help="비교할 진폭 [rad] (빈 값 = 전부)")
    ap.add_argument("--joints", nargs="+", default=["shoulder_lift", "elbow_flex"])
    ap.add_argument("--model", choices=("ideal", "M1"), default="M1")
    ap.add_argument("--variant", default=None, choices=list(VARIANTS), help="태그 없는 파일의 변형 강제 지정")
    ap.add_argument("--out", default=None, help="표 YAML 저장 경로")
    a = ap.parse_args()
    paths = sorted({Path(p) for p in a.csv})
    table = analyze(paths, a.joints, a.amps or None, a.model, a.variant)
    print_table(table)
    print("\n읽는 법: tau 10%범위 = 비용 ≤ 1.1×최소 인 τ 격자 범위(격자 0.02,0.04,0.07,0.10,0.15,0.22,0.30 → 세밀화 0.01).")
    print("         변형 간 τ 차이가 같은 설정 반복(D2 vs D5-base) 차이와 10%범위보다 클 때만 설정 효과로 본다.")
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(yaml.safe_dump({"amps": a.amps, "model": a.model, "rows": table},
                                              sort_keys=False, allow_unicode=True), encoding="utf-8")
        print(f"저장: {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
