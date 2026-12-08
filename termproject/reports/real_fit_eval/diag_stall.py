"""W9: real_fit 접근 정체 기전 확인 (1회차 trace → 측정/명령 제어점, 관절 갭, 행동).

  python reports/real_fit_eval/diag_stall.py --run A_front_v1_r1:final --preset raw+chc+freeze --suite real_fit --seed 0
출력: 1 s 간격 요약 행 + 마지막 상태. 같은 회차의 trace 를 out/diag_<tag>.csv 로 남긴다.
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

import tools.sim_faults as _sf  # noqa: E402
from reports.jitter_fix.eval_faults import SUITES, jetson_spec, preset_cfg  # noqa: E402

_CUBE: list = []


class _RecRobot(_sf.RealisticSimRobot):
    def step_q(self, *a, **k):
        out = super().step_q(*a, **k)
        cp = self.cube_pos()
        _CUBE.append((float(cp[0]), float(cp[1]), float(cp[2] - self.rest_z), int(out[4]["stage"])))
        return out


_sf.RealisticSimRobot = _RecRobot
J = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="A_front_v1_r1:final")
    ap.add_argument("--preset", default="raw+chc+freeze")
    ap.add_argument("--suite", default="real_fit")
    ap.add_argument("--jetson", default="pc")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "diag"))
    a = ap.parse_args()
    rn, wh = a.run.split(":")
    f = dict(SUITES[a.suite]["faults"])
    js = jetson_spec(a.jetson)
    if js is not None:
        f["jetson"] = js
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = f"{rn}_{a.preset.replace('+', 'p')}_{a.suite}_{a.jetson.replace(',', '_').replace('=', '')}_s{a.seed}"
    tp = out / f"diag_{tag}.csv"
    res = _sf.run_episode(run=rn, faults=f, adapter_cfg=preset_cfg(a.preset), seed=a.seed, trace_path=tp,
                          which=wh, use_recovery=True)
    rows = list(csv.DictReader(tp.open(encoding="utf-8")))
    from pickplace.env import DEFAULT_MODEL
    from pickplace.kinematics import ArmKinematics
    kin = ArmKinematics(DEFAULT_MODEL)
    print("RESULT", res["end_reason"], "max_stage", res["max_stage"], "max_stall_s", res["max_stall_s"])
    print("   t  stg  gp_meas(x,y,z mm)      gp_cmd(z mm)  cube(x,y mm)  gap lift/elbow/wflex mrad  "
          "a_dx a_dz trimL trimE")
    n = min(len(rows), len(_CUBE))
    for i in list(range(0, n, 20)) + [n - 1]:
        r = rows[i]
        q = np.array([float(r[f"q_{j}"]) for j in J])
        qt = q.copy()
        for k, j in enumerate(J[:5]):
            qt[k] = float(r[f"tgt_{j}"])
        qt[1] += float(r["trim_lift"])
        qt[2] += float(r["trim_elbow"])
        gm = kin.fk(q)["grasp_point"] * 1000
        gc = kin.fk(qt)["grasp_point"] * 1000
        c = _CUBE[i]
        gap = (qt[1:4] - q[1:4]) * 1000
        print(f"{float(r['t']):5.2f} {c[3]:2d}  ({gm[0]:6.1f},{gm[1]:6.1f},{gm[2]:5.1f})  "
              f"({gc[0]:6.1f},{gc[2]:5.1f})  ({c[0]*1000:6.1f},{c[1]*1000:5.1f})  "
              f"{gap[0]:6.1f} {gap[1]:6.1f} {gap[2]:6.1f}   {float(r['a_dx']):5.2f} {float(r['a_dz']):5.2f} "
              f"{float(r['trim_lift']):6.3f} {float(r['trim_elbow']):6.3f}")


if __name__ == "__main__":
    main()
