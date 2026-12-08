"""운반 구간(stage 2) 떨림 지표 — 관문 지표(zosc, adz_rev)와 10 Hz(2스텝 주기) 대역 지표를 함께 계산.

zosc_mm  : std(diff(gp_z))/2  (tools.jitter_counterfactual 정의 — 정상 상승·하강 속도 변화도 포함)
a10_mm   : 2스텝 주기 성분 진폭. hp_k = z_k − (z_{k−1}+z_{k+1})/2,  A = std(hp)/2
           (z = A·(−1)^k 이면 정확히 A, 매끄러운 운동은 ≈ z''·dt²/2 로 거의 0)
adz_rev  : a_dz 증감 반전 횟수/s (관문 정의 그대로)
adz_a10  : a_dz 의 2스텝 주기 성분 진폭 (같은 hp 식)
adz_rev_db : |Δa_dz| > 0.02 인 변화만 세는 증감 반전 횟수/s (거의 평평한 a_dz 의 미세 부호 변화 제외)
zosc_flat  : zosc 를 운반 중 '높이 유지' 구간(|v| < 2 mm/스텝)에서만 계산 (놓기 하강 제외)
f_peak   : gp_z 속도(diff) 스펙트럼 최대 주파수 [Hz]

  python reports/jitter_fix/jitter_metrics.py --runs A_sym_horiz_p90:final A_sym_horiz_p90_uni:best A_sym_horiz_p90_uni:final
"""
from __future__ import annotations

import argparse
import concurrent.futures
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def a10(x):
    x = np.asarray(x, float)
    if len(x) < 5:
        return float("nan")
    hp = x[1:-1] - 0.5 * (x[:-2] + x[2:])
    return float(np.std(hp) / 2)


def episode(args):
    run, which, seed = args
    from pickplace.env import PickPlaceEnv
    from pickplace.evaluate import load_policy
    rd = ROOT / "runs" / run
    cfg = yaml.safe_load((rd / "run_config.yaml").read_text(encoding="utf-8"))
    model = load_policy(rd / f"policy_{which}.zip", cfg["training"]["algorithm"])
    env = PickPlaceEnv(config=cfg)
    obs, info = env.reset(seed=seed)
    rows, done = [], False
    while not done:
        a, _ = model.predict(obs, deterministic=True)
        obs, _, te, tr, info = env.step(a)
        done = te or tr
        rows.append((info.get("stage", 0), float(a[2]), float(env.kin.fk(env.joint_q())["grasp_point"][2])))
    R = np.array(rows, float)
    m = R[:, 0] == 2
    out = {"run": f"{run}:{which}", "seed": seed, "ok": bool(info["is_success"]), "why": info["end_reason"],
           "carry": m.sum() * 0.05}
    if m.sum() < 8:
        out.update(zosc=np.nan, a10=np.nan, adz_rev=np.nan, adz_a10=np.nan, f_peak=np.nan,
                   adz_rev_db=np.nan, zosc_flat=np.nan)
        return out
    z, adz = R[m, 2], R[m, 1]
    dur = m.sum() * 0.05
    v = np.diff(z)
    spec = np.abs(np.fft.rfft(v - v.mean()))
    freqs = np.fft.rfftfreq(len(v), d=0.05)
    out.update(zosc=np.std(v) / 2 * 1000, a10=a10(z) * 1000,
               adz_rev=(np.diff(np.sign(np.diff(adz))) != 0).sum() / dur, adz_a10=a10(adz),
               f_peak=float(freqs[1:][np.argmax(spec[1:])]))
    da = np.diff(adz)
    da = da[np.abs(da) > 0.02]
    out["adz_rev_db"] = float((np.sign(da[1:]) != np.sign(da[:-1])).sum()) / dur if len(da) > 1 else 0.0
    vf = v[np.abs(v) < 0.002]
    out["zosc_flat"] = float(np.std(vf) / 2 * 1000) if len(vf) > 4 else float("nan")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--seeds", type=int, nargs="*", default=list(range(10)))
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    tasks = [(rw.split(":")[0], rw.split(":")[1], s) for rw in a.runs for s in a.seeds]
    with concurrent.futures.ProcessPoolExecutor(max_workers=a.workers) as ex:
        res = list(ex.map(episode, tasks))
    keys = ["zosc", "zosc_flat", "a10", "adz_rev", "adz_rev_db", "adz_a10", "f_peak", "carry"]
    print(f"{'run':28s} {'seed':>4s} {'ok':>5s} {'end':>17s} " + " ".join(f"{k:>10s}" for k in keys))
    for rw in a.runs:
        rs = [r for r in res if r["run"] == rw]
        for r in rs:
            print(f"{rw:28s} {r['seed']:4d} {str(r['ok']):>5s} {r['why']:>17s} " + " ".join(f"{r[k]:10.3f}" for k in keys))
        M = {k: float(np.nanmean([r[k] for r in rs])) for k in keys}
        print(f"{rw:28s} MEAN  success {sum(r['ok'] for r in rs)}/{len(rs)}  " +
              "  ".join(f"{k} {M[k]:.3f}" for k in keys) + "\n")


if __name__ == "__main__":
    main()
