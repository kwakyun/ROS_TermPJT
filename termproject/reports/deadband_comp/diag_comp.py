"""W6 진단: 한 회차를 Jetson 모델(보상 mode)로 돌려 trace 와 Jetson 틱 기록을 남긴다.

  python reports/deadband_comp/diag_comp.py --run A_front_v1_r1:final --preset raw+chc+freeze \
      --suite joint_db_day2 --jetson directional --seeds 0 1 --out reports/deadband_comp/diag
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import tools.sim_faults as sf  # noqa: E402
from reports.jitter_fix.eval_faults import SUITES, jetson_spec, preset_cfg  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="A_front_v1_r1:final")
    ap.add_argument("--preset", default="raw+chc+freeze")
    ap.add_argument("--suite", default="joint_db_day2")
    ap.add_argument("--jetson", default="directional")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--out", default=str(ROOT / "reports" / "deadband_comp" / "diag"))
    a = ap.parse_args()
    run, which = a.run.split(":")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tick_log: list = []
    orig_tick = sf.JetsonModel.tick

    def tick(self, cmd):
        w = orig_tick(self, cmd)
        tick_log.append([self.phys, *np.round(cmd, 4), *np.round(self.meas, 4), *np.round(w, 4),
                         *self.state.engaged])
        return w
    sf.JetsonModel.tick = tick
    for s in a.seeds:
        tick_log.clear()
        f = dict(SUITES[a.suite]["faults"])
        js = jetson_spec(a.jetson)
        if js is not None:
            f["jetson"] = js
        tag = f"{run}_{which}_{a.preset}_{a.suite}_{a.jetson}_s{s}".replace("+", "p").replace(",", "_").replace("=", "")
        r = sf.run_episode(run=run, faults=f, adapter_cfg=preset_cfg(a.preset), seed=s,
                           trace_path=out / f"trace_{tag}.csv", which=which, use_recovery=True)
        if tick_log:
            with (out / f"ticks_{tag}.csv").open("w", newline="", encoding="utf-8") as fh:
                w = csv.writer(fh)
                w.writerow(["phys", *[f"cmd{j}" for j in range(6)], *[f"meas{j}" for j in range(6)],
                            *[f"w{j}" for j in range(6)], *[f"eng{j}" for j in range(6)]])
                w.writerows(tick_log)
        print(s, r["end_reason"], {k: v for k, v in r.items() if k.startswith("jet_")}, r["max_stage"], flush=True)


if __name__ == "__main__":
    main()
