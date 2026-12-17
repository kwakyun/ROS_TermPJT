"""W7: obs_attribution.json 요약 출력."""
import json, os
d = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "obs_attribution.json"), encoding="utf-8"))
for n, e in d.items():
    if isinstance(e, str):
        print(n, e); continue
    so = e["sim_obs"]
    print(f"#{n} sim_release_t={e['sim_release_t']} sim gp_z={so['gp_z']*1000:.0f}mm est_x={so['cube_x']:.4f} tf={so['time_frac']:.2f} margin={so['margin_norm']*25:.1f}mm q_grip={so['q_gripper']:.3f}")
    for s in ("A_air_over_goal", "B_low_near_goal"):
        x = e[s]
        if not x.get("n"):
            print("  ", s, "n=0"); continue
        ro = x["rep_obs"]
        print(f"   {s}: n={x['n']} t={x['t_range']} a_grip_med={x['a_grip_median']} open={x['open_ticks']} | rep gp_z={ro['gp_z']*1000:.0f} est_x={ro['cube_x']:.4f} tf={ro['time_frac']:.2f} margin={ro['margin_norm']*25:.1f} q_grip={ro['q_gripper']:.3f}")
        print("      swap:", {k: v for k, v in x["swap_one_group[median,open_ticks]"].items()})
