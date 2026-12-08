"""W1 before/after 그림: seed 3 운반 구간 a_dz·gp_z (trace_sim_episode CSV) + 고정 행동 shoulder_lift 증분.

  python reports/jitter_fix/make_figs.py
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

TRACES = [("A_sym_horiz_p90 final (per_joint)", HERE / "traces" / "A_sym_horiz_p90_final_seed3.csv", "#888888"),
          ("A_sym_horiz_p90_uni best (uniform)", HERE / "traces" / "A_sym_horiz_p90_uni_best_seed3.csv", "#1f77b4"),
          ("A_sym_horiz_p90_uni final (uniform)", HERE / "traces" / "A_sym_horiz_p90_uni_final_seed3.csv", "#d62728")]


def load(p: Path):
    rows = list(csv.DictReader(p.open(encoding="utf-8")))
    f = lambda k: np.array([float(r[k]) for r in rows])  # noqa: E731
    st = np.array([int(float(r["stage"] or 0)) for r in rows])
    return f("t"), f("a_dz"), f("gp_z") * 1000, st


def main():
    fig, ax = plt.subplots(3, 1, figsize=(10, 9))
    for lab, p, c in TRACES:
        if not p.exists():
            continue
        t, adz, gz, st = load(p)
        m = st == 2
        if m.sum() < 2:
            continue
        t0 = t[m][0]
        ax[0].plot(t[m] - t0, adz[m], color=c, lw=1.2, label=f"{lab}  carry {m.sum() * 0.05:.2f}s")
        ax[1].plot(t[m] - t0, gz[m], color=c, lw=1.2, label=lab)
    ax[0].set_ylabel("policy a_dz"); ax[0].set_title("seed 3 carry (stage 2): policy a_dz")
    ax[1].set_ylabel("grasp point z [mm]"); ax[1].set_xlabel("time since lift [s]")
    ax[0].legend(fontsize=8); ax[1].legend(fontsize=8)
    for a_ in ax[:2]:
        a_.grid(alpha=0.3)
    # 고정 행동 시험 (정책 없음): shoulder_lift 한 스텝 증분
    import yaml
    from pickplace.evaluate import load_policy
    from tools.jitter_plant_test import trial
    rd = ROOT / "runs" / "A_sym_horiz_p90"
    cfg = yaml.safe_load((rd / "run_config.yaml").read_text(encoding="utf-8"))
    model = load_policy(rd / "policy_final.zip", cfg["training"]["algorithm"])
    for uni, c, lab in ((False, "#888888", "per_joint"), (True, "#1f77b4", "uniform")):
        zo, rev, _ = trial(model, cfg, 3, [0.34, 0.0, 0.10, 0.0, 1.0], uniform=uni)
        # 증분 전체를 다시 얻기 위해 trial 내부와 같은 절차로 30 스텝 기록
        from pickplace.env import PickPlaceEnv
        from tools.jitter_counterfactual import with_rate_limit
        env = PickPlaceEnv(config=with_rate_limit(cfg, "uniform" if uni else "per_joint"))
        obs, info = env.reset(seed=3)
        while True:
            a, _ = model.predict(obs, deterministic=True)
            obs, _, te, tr, info = env.step(a)
            if info.get("stage", 0) == 2 or te or tr:
                break
        lift = []
        for _ in range(40):
            env.step(np.array([0.34, 0.0, 0.10, 0.0, 1.0]))
            lift.append(env.joint_q()[1])
        dl = np.diff(lift)[9:]
        ax[2].plot(np.arange(len(dl)) * 0.05, dl, "o-", color=c, ms=3,
                   label=f"{lab}: zosc {zo:.3f} mm, lift rev {rev:.1f}/s")
    ax[2].set_title("constant action (dx .34, dz .10), no policy: shoulder_lift increment per step")
    ax[2].set_ylabel("Δq lift [rad/step]"); ax[2].set_xlabel("time [s]"); ax[2].legend(fontsize=8); ax[2].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(HERE / "before_after_seed3.png", dpi=120)
    print(HERE / "before_after_seed3.png")


if __name__ == "__main__":
    main()
