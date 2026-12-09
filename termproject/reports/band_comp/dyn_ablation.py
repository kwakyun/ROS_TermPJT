"""W12: real_fit 동역학 성분 분리 (띠 0 / 지연 / τ 배율). 서보 모델만 바꾸고 나머지는 eval_faults real_fit 과 같다.
  python reports/band_comp/dyn_ablation.py --runs A_front_v2_r1cmd:best A_front_v1_r1:best
"""
from __future__ import annotations

import argparse
import concurrent.futures
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

VARIANTS = {  # name: (band_scale, lag_s, tau_scale)
    "dyn_only": (0.0, None, 1.0), "tau_only": (0.0, 0.0, 1.0), "lag_only": (0.0, None, 0.0),
    "tau_half": (0.0, 0.0, 0.5), "band_tau_half_lag": (1.0, None, 0.5),
    **{f"full_tau{int(t * 100)}": (1.0, None, t) for t in (0.6, 0.7, 0.8, 0.9, 1.0)},
}


def _one(task):
    run, which, var, seed, preset, jspec = task
    import tools.servo_models as sm
    import tools.sim_faults as sf
    from reports.jitter_fix.eval_faults import SUITES, jetson_spec, preset_cfg
    bs, lag, ts = VARIANTS[var]
    if not hasattr(sm, "_orig_preset_params"):      # 풀 워커 재사용 시 패치가 중첩되지 않게 원본을 한 번만 잡는다
        sm._orig_preset_params = sm.preset_params
    orig = sm._orig_preset_params

    def patched(p, n=6, fit=None, fit_path=None):
        d = orig(p, n=n, fit=fit, fit_path=fit_path)
        d["band_lo_rad"] = [bs * v for v in d["band_lo_rad"]]
        d["band_hi_rad"] = [bs * v for v in d["band_hi_rad"]]
        if lag is not None:
            d["lag_s"] = lag
        d["resp_tau_s"] = [ts * v for v in d["resp_tau_s"]]
        return d
    sm.preset_params = patched
    f = dict(SUITES["real_fit"]["faults"])
    js = jetson_spec(jspec)
    if js is not None:
        f["jetson"] = js
    r = sf.run_episode(run=run, faults=f, adapter_cfg=preset_cfg(preset), seed=seed, which=which, use_recovery=True)
    return (f"{run}:{which}", var, bool(r["success"]), str(r["end_reason"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS))
    ap.add_argument("--preset", default="raw+chc+freeze")
    ap.add_argument("--jetson", default="tick,hz=100")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    tasks = [(*rw.split(":"), v, s, a.preset, a.jetson) for rw in a.runs for v in a.variants for s in range(10)]
    with concurrent.futures.ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(_one, tasks))
    for rw in a.runs:
        for v in a.variants:
            rs = [r for r in res if r[0] == rw and r[1] == v]
            ends: dict[str, int] = {}
            for r in rs:
                ends[r[3]] = ends.get(r[3], 0) + 1
            print(f"{rw:28s} {v:18s} {sum(r[2] for r in rs):2d}/{len(rs)}  {ends}")


if __name__ == "__main__":
    main()
