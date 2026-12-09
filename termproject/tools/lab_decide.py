"""실습 당일 현장 판정 (T2b): 서보 계단 CSV → 재피팅 → band 블록 → 축소 시뮬 판정 표 → "band on/off, 어떤 정책" 권고.

순서
  1. python -m tools.servo_identify --refit-only --refit <csv...> --out <out>/servo_fit.yaml   (원본은 건드리지 않음)
     재생 Jetson 설정 = --joints-config (기본 패키지 joints.yaml) + --joints-override (계단을 찍을 때의 설정과 같게)
  2. tools.make_band_comp → <out>/joints_band.yaml (Jetson ARM_IO_CONFIG 용 사본, control_hz = --hz)
  3. reports/jitter_fix/eval_faults.py 를 **이 프로세스 안에서** 부른다. 서보 플랜트(real_fit 프리셋)와 band 띠·τ 출처를
     새 servo_fit 로 돌리기 위해 환경변수 SERVO_FIT_PATH(tools.servo_models.servo_fit_path seam)를 설정한 뒤 워커를 띄운다
     (파일 교체 없음). 워커 쪽 경로와, 평가하는 band/lead 가 배포 사본 joints_band.yaml 과 같은지 검사한다.
  4. 판정 표(정책 × Jetson {tick, band+ff tau}, servo=write_speed) + 권고 → <out>/decision.md, decision.yaml

  python -m tools.lab_decide logs/real/servo_step_<D1>.csv logs/real/servo_step_<D2기본>.csv logs/real/servo_step_<D2뻗음>.csv
  python -m tools.lab_decide <csv...> --hz 50          # D4(100 Hz 틱 통계) 불통과 시
  python -m tools.lab_decide <csv...> --install-fit    # 판정 후 새 servo_fit 을 real/config 에 설치 (백업 남김)
  python -m tools.lab_decide --fit <기존 servo_fit.yaml> ...   # 재피팅 건너뛰기
"""
from __future__ import annotations

import argparse
import concurrent.futures
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.make_band_comp import format_summary, make_joints_config  # noqa: E402

DEFAULT_RUNS = ("A_front_v2_r1cmd:best", "A_front_v2b_view:best", "A_front_v1_r1:best")
DEFAULT_PRESET = "raw+chc+freeze"    # 러너 trim 끔 = Jetson band 단일 소유 (W12 와 같은 조건)
GATE_FRAC = 0.7                      # G_C: real_fit ≥ 7/10
REV_EPS = 0.005
TAU_ALERT_S = 0.25                   # docs/25 §7-5: τ·지연 > 0.25 s 면 보고
BAND_SHIFT_ALERT = 0.02              # docs/25 §7-5: 띠 변화 ≥ 0.02 rad 기록


def jetson_specs(hz: float, band_only: bool) -> dict[str, str]:
    h = f"{hz:g}"
    specs = {"tick": f"tick,hz={h},servo=write_speed",
             "band_ff": f"band,band=servo_fit,ff=servo_fit:tau,rev={REV_EPS},hz={h},servo=write_speed"}
    if band_only:
        specs["band"] = f"band,band=servo_fit,rev={REV_EPS},hz={h},servo=write_speed"
    return specs


def _worker_fit_path() -> str:
    import tools.servo_models as sm
    return str(sm.servo_fit_path())


def refit(csvs: list[str], out_dir: Path, joints_config: str | None = None,
          joints_override: str | None = None) -> tuple[Path, float]:
    fit = out_dir / "servo_fit.yaml"
    cmd = [sys.executable, "-m", "tools.servo_identify", "--refit-only", "--refit", *csvs,
           "--out", str(fit), "--report-dir", str(out_dir / "servo_identify")]
    if joints_config:
        cmd += ["--joints-config", joints_config]
    if joints_override:
        cmd += ["--joints-override", joints_override]
    print("[1/4] " + " ".join(cmd), flush=True)
    t0 = time.time()
    subprocess.run(cmd, cwd=str(ROOT), check=True)
    return fit, time.time() - t0


def compare_fits(new_fit: Path) -> list[str]:
    """새 피팅 vs 현재 real/config/servo_fit.yaml: 띠 변화·τ 경보 (docs/25 §7-5 확인 항목)."""
    from tools.servo_models import SERVO_FIT_DEFAULT_PATH, load_servo_fit
    new, old = load_servo_fit(new_fit), load_servo_fit(SERVO_FIT_DEFAULT_PATH)
    pn, po = new["models"][new["adopted"]]["params"], old["models"][old["adopted"]]["params"]
    out = [f"adopted {new['adopted']} (현재 {old['adopted']}), measured {dict(zip(new['joints'], new['measured']))}"]
    for j, n in enumerate(new["joints"]):
        if n == "gripper":
            continue
        dlo = pn["band_lo_rad"][j] - po["band_lo_rad"][j]
        dhi = pn["band_hi_rad"][j] - po["band_hi_rad"][j]
        tau, lag = pn["resp_tau_s_by_joint"][j], pn["lag_s_by_joint"][j]
        flag = []
        if new["measured"][j] and max(abs(dlo), abs(dhi)) >= BAND_SHIFT_ALERT:
            flag.append("띠 변화≥0.02")
        if new["measured"][j] and max(tau, lag) > TAU_ALERT_S:
            flag.append("τ/지연>0.25s 보고")
        out.append(f"  {n:14s} meas {str(new['measured'][j])[0]}  band [{pn['band_lo_rad'][j]:+.4f}, "
                   f"{pn['band_hi_rad'][j]:+.4f}] (Δ {dlo:+.4f}/{dhi:+.4f})  τ {tau:.3f}  lag {lag:.3f}  {' '.join(flag)}")
    return out


def run_eval(fit: Path, joints_band: Path, runs: list[str], suites: list[str], seeds: int, workers: int,
             specs: dict[str, str], out_dir: Path, preset: str) -> dict[str, Any]:
    """eval_faults.main 을 새 servo_fit 로 실행. 반환 = summary dict (label → suite → stats)."""
    import tools.servo_models as sm
    fit = Path(fit).resolve()
    os.environ[sm.SERVO_FIT_ENV] = str(fit)      # 단일 seam: servo_models.servo_fit_path() (워커는 환경을 물려받음)
    if sm.servo_fit_path().resolve() != fit:
        raise AssertionError(f"servo_fit_path() {sm.servo_fit_path()} != {fit}")
    # 평가하는 band 보상 = 배포하는 사본의 band 블록 (같은 함수·같은 파일에서 나왔는지 다시 확인)
    from tools.sim_faults import measured_band, measured_lead
    sys.path.insert(0, str(ROOT / "jetson_ws" / "src" / "termproject_hw"))
    from termproject_hw.hardware_interface import load_joint_config
    jc = load_joint_config(str(joints_band))
    fitd = sm.load_servo_fit()
    order = [fitd["joints"].index(n) for n in jc.joint_names]
    lo, hi = measured_band("servo_fit")
    ld = measured_lead("servo_fit:tau")
    for key, want in (("band_lo_rad", lo), ("band_hi_rad", hi), ("lead_s", ld)):
        got = list(getattr(jc.deadband_comp, key))
        if any(abs(got[k] - want[i]) > 1e-12 for k, i in enumerate(order)):
            raise AssertionError(f"evaluated {key} != deployed joints_band.yaml {key}")
    with concurrent.futures.ProcessPoolExecutor(1) as ex:
        wp = ex.submit(_worker_fit_path).result()
    if Path(wp).resolve() != fit:
        raise AssertionError(f"worker servo_fit path {wp} != {fit}")
    import reports.jitter_fix.eval_faults as ef
    for s in suites:
        ef.SUITES[s]["seeds"] = list(range(seeds))
    argv = ["eval_faults", "--runs", *runs, "--suites", *suites, "--presets", preset,
            "--jetson", *specs.values(), "--workers", str(workers), "--out", str(out_dir / "eval"), "--tag", "lab"]
    print("[3/4] eval_faults " + " ".join(argv[1:]), flush=True)
    old = sys.argv
    sys.argv = argv
    try:
        ef.main()
    finally:
        sys.argv = old
    return yaml.safe_load((out_dir / "eval" / "summary_lab.yaml").read_text(encoding="utf-8"))


def decide(summary: dict, runs: list[str], suites: list[str], specs: dict[str, str], preset: str,
           unmeasured: list[str]) -> tuple[list[str], dict[str, Any]]:
    """판정 표와 권고. 기준 suite = suites[0] (real_fit). 관문 = ceil(0.7 n)."""
    import math
    rows, cells = [], {}
    head = f"| 정책 | " + " | ".join(f"{k} ({s})" for s in suites for k in specs) + " |"
    rows += [head, "|" + "---|" * (1 + len(suites) * len(specs))]
    for rw in runs:
        line = [rw]
        for s in suites:
            for k, sp in specs.items():
                st = summary[f"{rw}@{preset}#{sp}"][s]
                cells[(rw, s, k)] = st
                line.append(f"{st['successes']}/{st['n']} te {st.get('jet_track_err_mrad_mean')} "
                            f"ov {st.get('jet_overshoot_rad_max')}")
        rows.append("| " + " | ".join(line) + " |")
    s0 = suites[0]
    n = next(iter(cells.values()))["n"]
    gate = math.ceil(GATE_FRAC * n)
    margin = max(1, round(0.2 * n))

    def best(kind):
        cand = [(cells[(rw, s0, kind)]["successes"], -(cells[(rw, s0, kind)].get("jet_track_err_mrad_mean") or 1e9), rw)
                for rw in runs if (rw, s0, kind) in cells]
        return max(cand) if cand else (-1, 0, None)
    bt, bb = best("tick"), best("band_ff")
    rec: dict[str, Any] = {"suite": s0, "n": n, "gate": gate, "margin": margin,
                           "best_tick": {"policy": bt[2], "successes": bt[0]},
                           "best_band_ff": {"policy": bb[2], "successes": bb[0]}, "unmeasured_critical": unmeasured}
    if bb[0] >= gate and bb[0] >= bt[0] + margin:
        rec.update(band="on", policy=bb[2], verdict="pass",
                   why=f"band+ff {bb[0]}/{n} ≥ 관문 {gate} 이고 tick 최선 {bt[0]}/{n} 보다 {margin} 이상 높음")
    elif bt[0] >= gate:
        rec.update(band="off", policy=bt[2], verdict="pass",
                   why=f"tick {bt[0]}/{n} ≥ 관문 {gate}; band 이득 {bb[0] - bt[0]} < {margin} → 단순한 쪽(off)")
    else:
        pick = ("on", bb[2], bb[0]) if bb[0] >= bt[0] + margin else ("off", bt[2], bt[0])
        rec.update(band=pick[0], policy=pick[1], verdict="below_gate",
                   why=f"관문 {gate}/{n} 미달 (tick 최선 {bt[0]}, band+ff 최선 {bb[0]}). 시뮬상 최선은 band {pick[0]} + "
                       f"{pick[1]} ({pick[2]}/{n}) 이나 G_C 미달 — 정식 회차 전 코디네이터 판단 필요")
    if rec["band"] == "on" and unmeasured:
        rec["verdict"] = "blocked_unmeasured"
        rec["why"] += f"; 그러나 {unmeasured} 미측정 → band 금지 (D1 후 재실행)"
    return rows, rec


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("csvs", nargs="*", help="서보 계단 CSV (logs/real/servo_step_*.csv)")
    ap.add_argument("--fit", default=None, help="재피팅 건너뛰고 이 servo_fit.yaml 사용")
    ap.add_argument("--out-dir", default=None, help="출력 폴더 (기본 reports/band_comp/lab/<시각>)")
    ap.add_argument("--runs", nargs="+", default=list(DEFAULT_RUNS))
    ap.add_argument("--suites", nargs="+", default=["real_fit"], help="첫 항목이 판정 기준 (real_fit 계열)")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--hz", type=float, default=100.0, help="Jetson control_hz (D4 통과 100, 아니면 50)")
    ap.add_argument("--preset", default=DEFAULT_PRESET)
    ap.add_argument("--joints-config", default=None,
                    help="재피팅 재생용 joints.yaml (servo_identify --joints-config, 기본 패키지 원본)")
    ap.add_argument("--joints-override", default=None,
                    help="재생 설정 덮어쓰기 control_hz=..,write_speed=..,write_acceleration=.. (계단을 찍을 때의 Jetson 설정)")
    ap.add_argument("--with-band-only", action="store_true", help="band(앞먹임 없음) 열 추가")
    ap.add_argument("--install-fit", action="store_true",
                    help="판정 후 새 servo_fit 을 real/config/servo_fit.yaml 에 설치 (기존 파일은 <out>/servo_fit.prev.yaml 백업)")
    a = ap.parse_args(argv)
    if not a.csvs and not a.fit:
        ap.error("계단 CSV 또는 --fit 이 필요합니다")
    t_all = time.time()
    out_dir = Path(a.out_dir or ROOT / "reports" / "band_comp" / "lab" / datetime.now().strftime("%Y%m%d_%H%M%S"))
    out_dir.mkdir(parents=True, exist_ok=True)
    times: dict[str, float] = {}
    if a.fit:
        fit = Path(a.fit)
        times["refit_s"] = 0.0
    else:
        fit, times["refit_s"] = refit(a.csvs, out_dir, a.joints_config, a.joints_override)
    fit = Path(fit).resolve()
    cmp_lines = compare_fits(fit)
    print("\n".join(cmp_lines), flush=True)

    print("[2/4] make_band_comp", flush=True)
    rel_fit = fit.relative_to(ROOT) if fit.is_relative_to(ROOT) else fit
    s = make_joints_config(out_dir / "joints_band.yaml", fit_path=rel_fit, lead="tau", rev_eps_rad=REV_EPS,
                           control_hz=a.hz)
    print(format_summary(s), flush=True)

    specs = jetson_specs(a.hz, a.with_band_only)
    t0 = time.time()
    summary = run_eval(fit, out_dir / "joints_band.yaml", a.runs, a.suites, a.seeds, a.workers, specs, out_dir,
                       a.preset)
    times["eval_s"] = time.time() - t0

    rows, rec = decide(summary, a.runs, a.suites, specs, a.preset, s["unmeasured_critical"])
    times["total_s"] = time.time() - t_all
    rec["times_s"] = {k: round(v, 1) for k, v in times.items()}
    rec["jetson_specs"] = specs
    rec["fit"] = str(fit)
    rec["joints_band"] = str(out_dir / "joints_band.yaml")
    rec["seeds"] = a.seeds
    act = []
    if rec["band"] == "on" and rec["verdict"] == "pass":
        act = [f"- Jetson: `{out_dir.name}/joints_band.yaml` 를 Jetson 으로 복사 → "
               "`ARM_IO_CONFIG=<사본> ros2 run termproject_hw arm_io` (로그 control_hz·deadband_comp=band 확인)",
               "- 러너: `trim_ki: 0` (단일 소유자). 정책 `--run " + str(rec["policy"]).split(":")[0] + "`",
               "- 정식 회차 전 `reports/band_comp/SAFETY.md` 공중 왕복 판정 필수"]
    else:
        act = ["- Jetson: 원본 joints.yaml (band off). 러너 trim 은 real.yaml 그대로",
               f"- 정책 `--run {str(rec['policy']).split(':')[0]}`" if rec["policy"] else "- 정책: 없음"]
    md = ["# 현장 판정 (tools/lab_decide.py)", "",
          f"- fit: `{fit.name}` · Jetson {a.hz:g} Hz · preset `{a.preset}` · seeds {a.seeds} · 관문 {rec['gate']}/{rec['n']}",
          f"- 소요: 재피팅 {times['refit_s']:.0f} s, 평가 {times['eval_s']:.0f} s, 전체 {times['total_s']:.0f} s", "",
          "## 서보 피팅", "```", *cmp_lines, "```", "", "## 판정 표 (te = jet_track_err mrad 평균, ov = jet_overshoot rad 최대)",
          *rows, "", "## 권고",
          f"- **band {rec['band']}**, 정책 **{rec['policy']}** — 판정 `{rec['verdict']}`", f"- 근거: {rec['why']}", *act]
    (out_dir / "decision.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (out_dir / "decision.yaml").write_text(yaml.safe_dump(rec, allow_unicode=True, sort_keys=False), encoding="utf-8")
    print("\n[4/4] " + "\n".join(md[md.index("## 판정 표 (te = jet_track_err mrad 평균, ov = jet_overshoot rad 최대)"):]))

    if a.install_fit and not a.fit:
        from tools.servo_models import ROOT as SM_ROOT
        dst = SM_ROOT / "real" / "config" / "servo_fit.yaml"
        bak = out_dir / "servo_fit.prev.yaml"
        shutil.copy2(dst, bak)
        shutil.copy2(fit, dst)
        print(f"[install] {fit} → {dst} (백업 {bak}; 롤백: cp {bak} {dst} 또는 git checkout)")
    print(f"[done] {out_dir}  전체 {times['total_s']:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
