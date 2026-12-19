"""W7: obs_attribution 보완 — 시뮬 개방 관측에 실물 '공중 목표 위'(A) 관측의 특징 묶음 하나만 넣었을 때 a_grip.

어떤 묶음 하나만으로도 개방(<= release_open_thresh)이 닫힘으로 바뀌는지 본다(묶음별 지배력).
또 실물 관측에 시뮬 관측 묶음을 두 개씩 넣는 쌍 치환으로 개방되는 조합을 찾는다.
"""
import json, sys, itertools
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from no_release_replay import NO_RELEASE, load_stack, replay, predict_grip  # noqa
from obs_attribution import GROUPS, POSES, sim_release_obs  # noqa
from pickplace.env import ROOT

cfg, rn, kin, model = load_stack(ROOT / "real/config/real.yaml", "A_front_p25_h1", "final")
goal = np.array([0.39, 0.0]); thr = rn["release_open_thresh"]
out = {}
for num, stem in NO_RELEASE.items():
    x, y, yaw, b = POSES[num]
    o_sim, _ = sim_release_obs(cfg, model, x, y, yaw, b)
    _, recs = replay(ROOT / "logs/real" / f"{stem}.csv", cfg, rn, kin, model)
    A = [r["obs"] for r in recs if r is not None and r["grasped"] and not r["latched"]
         and r["obs"][8] >= 0.025 and np.linalg.norm(r["obs"][11:13] - goal) <= 0.012]
    if not A:
        continue
    keep = {}
    for g, idx in GROUPS.items():
        v = []
        for o in A:
            s = o_sim.copy(); s[idx] = o[idx]; v.append(predict_grip(model, s))
        keep[g] = [round(float(np.median(v)), 3), round(float(np.mean(np.array(v) <= thr)), 2)]
    pairs = {}
    for g1, g2 in itertools.combinations(GROUPS, 2):
        v = []
        for o in A:
            s = o.copy(); s[GROUPS[g1]] = o_sim[GROUPS[g1]]; s[GROUPS[g2]] = o_sim[GROUPS[g2]]
            v.append(predict_grip(model, s))
        frac = float(np.mean(np.array(v) <= thr))
        if frac >= 0.2:
            pairs[f"{g1}+{g2}"] = [round(float(np.median(v)), 3), round(frac, 2)]
    out[num] = {"n_A": len(A), "sim_with_one_real_group[median,open_frac]": keep, "real_with_two_sim_groups(open_frac>=0.2)": pairs}
    print(num, json.dumps(out[num], ensure_ascii=False), flush=True)
(ROOT / "reports/real_inrange/obs_keep_one.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
