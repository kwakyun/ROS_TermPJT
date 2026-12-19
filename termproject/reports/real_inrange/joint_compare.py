"""W7: 시뮬 개방 관측 vs 실물 '공중 목표 위' 대표 관측 — 관절·그립점·시간 비교 (obs_attribution.json)."""
import json, os
d = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "obs_attribution.json"), encoding="utf-8"))
keys = ["q_shoulder_pan", "q_shoulder_lift", "q_elbow_flex", "q_wrist_flex", "q_wrist_roll", "gp_x", "gp_z", "cube_x", "time_frac", "gyaw_s2", "gyaw_c2"]
print("num  src  " + " ".join(k.replace("q_", "")[:9].rjust(9) for k in keys))
for n, e in d.items():
    if isinstance(e, str): continue
    for src, o in (("sim", e["sim_obs"]), ("realA", e["A_air_over_goal"].get("rep_obs")), ("realB", e["B_low_near_goal"].get("rep_obs"))):
        if o: print(f"{n:>3} {src:5s} " + " ".join(f"{o[k]:9.4f}" for k in keys))
