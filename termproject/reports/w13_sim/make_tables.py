"""W13 summary_*.yaml → README 용 마크다운 표 (정책 × Jetson × 스위트: 성공, 단계 도달, 추종 오차).

  python reports/w13_sim/make_tables.py reports/w13_sim/summary_realfit.yaml reports/w13_sim/summary_ideal_occ.yaml
"""
from __future__ import annotations

import sys
from pathlib import Path

import yaml

JET = {"tick,hz=100": "tick", "tick,hz=100,vs=0.5": "tick vs0.5", "tick,hz=100,vs=0.7": "tick vs0.7",
       "band,band=real_fit,ff=real_fit:tau,rev=0.005,hz=100,servo=write_speed": "band",
       "band,band=real_fit,ff=real_fit:tau,rev=0.005,hz=100,servo=write_speed,vs=0.7": "band vs0.7"}
POL = {"A_front_v1_r1:best@raw+chc+freeze": "v1_r1", "A_front_v2_r1cmd:best@raw+chc+freeze": "v2_r1cmd",
       "A_front_v2b_view:best@raw+chc+freeze": "v2b_view", "A_sym_horiz_p90:final@raw+chc+freeze": "p90 raw",
       "A_sym_horiz_p90:final": "p90 none"}
SUITES = ["ideal", "occ_real", "real_fit", "real_fit_pan0", "real_fit_pan_hi"]


def main(paths):
    data = {}
    for p in paths:
        for lab, v in yaml.safe_load(Path(p).read_text(encoding="utf-8")).items():
            data.setdefault(lab, {}).update(v)
    suites = [s for s in SUITES if any(s in v for v in data.values())]
    # 표 1: 성공 n/10 (스위트별) + real_fit 3종 합
    print("| 정책 | Jetson | " + " | ".join(suites) + " | real_fit 3종 합 |")
    print("|---|---|" + "---|" * (len(suites) + 1))
    for pk, pn in POL.items():
        for jk, jn in JET.items():
            lab = f"{pk}#{jk}"
            if lab not in data:
                continue
            row = data[lab]
            cells = [f"{row[s]['successes']}" if s in row else "—" for s in suites]
            tot = sum(row[s]["successes"] for s in ("real_fit", "real_fit_pan0", "real_fit_pan_hi") if s in row)
            print(f"| {pn} | {jn} | " + " | ".join(cells) + f" | **{tot}**/30 |")
    # 표 2: 단계 도달 분포 (파지/들어올림/내려놓음/해제/성공/끝 목표 안) + 추종 오차
    for s in suites:
        print(f"\n**{s}** — 단계 도달 (파지/들어올림/내려놓음/해제/성공 | 끝 목표 안), 추종 오차 te [mrad], 주요 종료")
        print("\n| 정책 | Jetson | 단계 | te | 종료 |")
        print("|---|---|---|---|---|")
        for pk, pn in POL.items():
            for jk, jn in JET.items():
                lab = f"{pk}#{jk}"
                if lab not in data or s not in data[lab]:
                    continue
                r = data[lab][s]
                st = r["stage_reach"]
                stg = "/".join(str(st[k]) for k in ("grasped", "lifted", "placed", "released", "success"))
                ends = ", ".join(f"{k} {v}" for k, v in sorted(r["end_reasons"].items(), key=lambda kv: -kv[1]))
                print(f"| {pn} | {jn} | {stg} \\| {st['in_goal_end']} | {r.get('jet_track_err_mrad_mean')} | {ends} |")


if __name__ == "__main__":
    main(sys.argv[1:])
