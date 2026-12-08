"""[W4] 대표 장면 렌더: 정책 에피소드에서 접근 직전(첫 닫기 명령) / 잡힘 / 운반 / 놓기 순간을
천장 카메라(top_view)와 옆 시점으로 저장한다.

  python reports/front_v1/render_scenes.py --run A_front_v1 --which final --seeds 3 9
결과: reports/front_v1/scene_<run>_<which>_s<seed>.png
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
OUT = ROOT / "reports" / "front_v1"


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import mujoco
    from pickplace.env import PickPlaceEnv
    from tools.release_repro import load_run

    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--which", default="final")
    ap.add_argument("--seeds", type=int, nargs="+", default=[3, 9])
    a = ap.parse_args()
    cfg, model = load_run(a.run, a.which)
    env = PickPlaceEnv(config=cfg, render_size=(480, 360))
    side = mujoco.MjvCamera()
    side.type = mujoco.mjtCamera.mjCAMERA_FREE
    side.lookat[:] = [0.32, 0.0, 0.03]
    side.azimuth, side.elevation, side.distance = 120.0, -18.0, 0.42
    for seed in a.seeds:
        obs, info = env.reset(seed=seed)
        shots, done, closed_once = [], False, False
        prev_stage = 0
        while not done:
            act, _ = model.predict(obs, deterministic=True)
            tag = None
            if act[4] > 0 and not closed_once:
                tag, closed_once = "pre-close", True
            obs, _, te, tr, info = env.step(act)
            done = te or tr
            st = info["stage"]
            if st != prev_stage and st in (1, 2, 3, 4):
                tag = {1: "grasped", 2: "lifted", 3: "placed", 4: "released"}[st]
            prev_stage = st
            if tag and len([s for s in shots if s[0] == tag]) == 0:
                top = env.render("top_view")
                env._renderer.update_scene(env.data, camera=side)
                shots.append((tag, info["sim_time"], top, env._renderer.render().copy()))
        n = len(shots)
        fig, ax = plt.subplots(2, max(n, 1), figsize=(3.2 * max(n, 1), 5.0))
        ax = np.atleast_2d(ax).reshape(2, -1)
        for i, (tag, t, top, sd) in enumerate(shots):
            ax[0, i].imshow(top[60:330, 100:420]); ax[0, i].set_title(f"{tag} t={t:.2f}s", fontsize=9)
            ax[1, i].imshow(sd)
            for r in (0, 1):
                ax[r, i].axis("off")
        fig.suptitle(f"{a.run} {a.which} seed {seed}: {info['end_reason']} ({info['sim_time']:.1f}s)", fontsize=10)
        fig.tight_layout()
        p = OUT / f"scene_{a.run}_{a.which}_s{seed}.png"
        fig.savefig(p, dpi=90)
        plt.close(fig)
        print("saved", p)


if __name__ == "__main__":
    main()
