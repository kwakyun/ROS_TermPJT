"""W8 보조 — (a) 실물 재생→이상 추종 전환(hybrid) 닫힘 Δ, (b) 닫힘 틱 개방 루프 행동 민감도, (c) 롤아웃·실물 시간축 비교.

termproject/ 에서: python3 reports/real_inrange/hybrid_openloop.py
출력: reports/real_inrange/hybrid.csv, openloop_close.csv, traj_compare.csv
PolicyCore 만 쓴다(닫힘 전 구간은 RealRunnerAdapter 와 행동이 같음 — replay_fidelity.json, 여기서도 parity 를 다시 잰다).
"""
from __future__ import annotations

import csv
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))

from empty_close_diag import OUT, first_close_idx, fq, load_stack, obs0_of, rows_of, trial_list  # noqa: E402
from pickplace.controller import PolicyCore  # noqa: E402

ACT = ("a_dx", "a_dy", "a_dz", "a_dyaw", "a_grip")


def obs_cube(r):
    vis = r["cube_visible"] == "1"
    return (np.array([float(r["cube_x"]), float(r["cube_y"])]) if vis else None), (float(r["cube_yaw"]) if vis else None)


def replay_to(core, kin, rows, n):
    """rows[0:n] 을 PolicyCore 로 재생. 반환: 행동 parity 최대값, 마지막 (obs, act)."""
    core.reset()
    md, last = 0.0, None
    for i in range(n):
        r = rows[i]
        cxy, cyaw = obs_cube(r)
        q_tgt, act, info = core.step(fq(r), cxy, cyaw)
        md = max(md, float(np.max(np.abs(np.asarray(act) - [float(r[k]) for k in ACT]))))
        last = (info["obs"].copy(), np.asarray(act).copy(), np.asarray(q_tgt).copy())
    return md, last


def continue_ideal(core, kin, q_start, cxy, cyaw, k0, max_steps=400):
    q = np.asarray(q_start, float).copy()
    traj = []
    for k in range(max_steps):
        q_tgt, act, info = core.step(q, cxy, cyaw)
        gp = kin.fk(q)["grasp_point"]
        traj.append(((k0 + k) * core.dt, (cxy[0] - gp[0]) * 1e3, (cxy[1] - gp[1]) * 1e3, gp[2] * 1e3, *np.asarray(act)))
        if act[4] > 0:
            return traj
        q = np.asarray(q_tgt, float)
    return traj


def main():
    cfg, model, kin = load_stack()
    core = PolicyCore(cfg, kin, model)
    hyb, ol, tc = [], [], []
    for tr in trial_list():
        rows = rows_of(tr["path"])
        ic = first_close_idx(rows)
        cxy, cyaw = obs0_of(rows)
        tag = {"file": tr["file"], "grasp": int(tr["first_grasp"]), "real_dx": round(tr["dx_mm"], 1),
               "real_dy": round(tr["dy_mm"], 1), "t_close_real": tr["t_close"]}
        # (a) hybrid: 0 = 처음부터 이상 추종, ic−K 에서 전환
        for sw in sorted({0, 20, 40, 60, 80, max(ic - 20, 0), max(ic - 10, 0), max(ic - 5, 0)}):
            if sw > ic:
                continue
            md, _ = replay_to(core, kin, rows, sw)
            q0 = fq(rows[sw])
            traj = continue_ideal(core, kin, q0, cxy, cyaw, sw)
            t, dx, dy, z, *a = traj[-1]
            hyb.append({**tag, "switch_i": sw, "switch_t": float(rows[sw]["t"]), "ic": ic, "parity_pre": round(md, 4),
                        "t_close": round(t, 2), "dx": round(dx, 1), "dy": round(dy, 1), "gpz": round(z, 1),
                        "closed": int(a[4] > 0)})
        # (c) 시간축 비교: 이상 롤아웃 vs 실물(측정 q) — Δ, a_dy, a_grip
        md, _ = replay_to(core, kin, rows, 0)
        traj = continue_ideal(core, kin, fq(rows[0]), cxy, cyaw, 0)
        for k, (t, dx, dy, z, adx, ady, adz, ayaw, ag) in enumerate(traj):
            if k % 2 == 0 or k == len(traj) - 1:
                tc.append({**tag, "src": "ideal", "t": round(t, 2), "dx": round(dx, 1), "dy": round(dy, 1), "gpz": round(z, 1),
                           "a_dx": round(adx, 3), "a_dy": round(ady, 3), "a_dz": round(adz, 3), "a_grip": round(ag, 3)})
        for i in range(0, ic + 1):
            if i % 2 and i != ic:
                continue
            r = rows[i]
            gp = kin.fk(fq(r))["grasp_point"]
            tc.append({**tag, "src": "real", "t": round(float(r["t"]), 2), "dx": round((cxy[0] - gp[0]) * 1e3, 1),
                       "dy": round((cxy[1] - gp[1]) * 1e3, 1), "gpz": round(gp[2] * 1e3, 1),
                       **{k: round(float(r[k]), 3) for k in ("a_dx", "a_dy", "a_dz", "a_grip")}})
        # (b) 닫힘 틱 개방 루프: 관측 성분 교란 → 행동
        md, (obs, act, _) = replay_to(core, kin, rows, ic + 1)
        tag["parity_close"] = round(md, 4)

        def probe(name, val, o):
            a, _ = model.predict(o.astype(np.float32), deterministic=True)
            ol.append({**tag, "probe": name, "value": val, **{k: round(float(v), 3) for k, v in zip(ACT, a)}})

        probe("base", 0, obs)
        for tf in (1.0, 0.9, 0.85, 0.8, 0.75):
            o = obs.copy(); o[27] = tf; probe("time_fraction", tf, o)
        for d in (-0.020, -0.015, -0.010, -0.005, 0.005, 0.010):   # 큐브 y 이동 = Δy 변화 (상대 성분만)
            o = obs.copy(); o[12] += d; o[17] += d; o[20] -= d; probe("cube_dy_mm", d * 1e3, o)
        for d in (-0.020, -0.010, 0.010):
            o = obs.copy(); o[11] += d; o[16] += d; o[19] -= d; probe("cube_dx_mm", d * 1e3, o)
        for d in (-0.004, 0.004):
            o = obs.copy(); o[5] += d; probe("q_gripper", d, o)
    for name, rows_ in (("hybrid.csv", hyb), ("openloop_close.csv", ol), ("traj_compare.csv", tc)):
        keys = list(dict.fromkeys(k for r in rows_ for k in r))
        with (OUT / name).open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows_)
        print(f"saved {OUT / name} ({len(rows_)})")


if __name__ == "__main__":
    main()
