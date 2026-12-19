"""W7: 실물 운반 틱의 정책 관측에 시뮬 '개방 직전' 관측의 특징 묶음을 하나씩 바꿔 넣어 a_grip 변화를 본다.

시뮬: 같은 시작 포즈·같은 관측 편향(GridEnv)에서 동결 정책이 처음 연 스텝(a_grip<=0)의 관측 o_sim.
실물: no_release_replay 와 같은 충실 재생으로 얻은 관측 중
  (A) '공중 목표 위' 틱 = 쥔 상태, 그립점 z>=25 mm, 추정이 목표 12 mm 안 (시뮬이 여는 상황과 같은 기하)
  (B) '판 근처' 틱   = 쥔 상태, 그립점 z<25 mm, 추정이 목표 25 mm 안
각 틱에서 a_grip(원래)과, 특징 묶음 g 를 o_sim 값으로 바꾼 a_grip 을 기록한다(묶음 하나씩 / 전부).
특징 묶음 경계는 observation.build_observation 순서를 따른다. 큐브 xy 관련 파생값은 함께 바꾼다.

실행 (termproject/): python3 reports/real_inrange/obs_attribution.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from no_release_replay import NO_RELEASE, OBS_LABELS, SUCCESS, load_stack, replay, predict_grip  # noqa: E402

from pickplace.env import ROOT  # noqa: E402
from tools.eval_grid import GridEnv  # noqa: E402

GROUPS = {
    "joints(0:5)": list(range(0, 5)), "q_grip(5)": [5], "gp_xyz(6:9)": [6, 7, 8], "gyaw(9:11)": [9, 10],
    "cube_xyz+rel(11:14,16:25)": [11, 12, 13, 16, 17, 18, 19, 20, 21, 22, 23, 24],
    "cube_yaw(14:16)": [14, 15], "grasp/closed(25:27)": [25, 26], "time_frac(27)": [27],
    "sym_align(28:30)": [28, 29], "margin(30:32)": [30, 31],
}
POSES = {4: (0.281, 0.011, -4.0, 0.0), 5: (0.282, 0.011, -5.0, 0.008), 16: (0.284, 0.006, 45.0, 0.008),
         20: (0.302, 0.035, 4.0, 0.008), 36: (0.275, -0.050, 2.0, 0.008), 40: (0.297, 0.028, 5.0, 0.008)}


def sim_release_obs(cfg, model, x, y, yaw, bias, seed=0):
    env = GridEnv(config=cfg, obs_bias_xy=(bias, 0.0))
    env.set_start(x, y, np.radians(yaw))
    obs, _ = env.reset(seed=seed)
    done, prev_closed, out = False, False, None
    while not done:
        a, _ = model.predict(obs, deterministic=True)
        if prev_closed and env.tracker.ever_lifted and float(a[4]) <= 0.0:
            out = (np.array(obs, dtype=np.float32), env.steps * env.dt)
            break
        prev_closed = bool(env.grip_closed_cmd)
        obs, _, term, trunc, _ = env.step(a)
        done = term or trunc
    env.close()
    return out


def main():
    cfg, rn, kin, model = load_stack(ROOT / "real/config/real.yaml", "A_front_p25_h1", "final")
    goal = np.array(cfg["task"]["goal"]["center_xy"], float)
    res = {}
    for num, stem in NO_RELEASE.items():
        x, y, yaw, b = POSES[num]
        so = sim_release_obs(cfg, model, x, y, yaw, b)
        if so is None:
            res[num] = "sim never opened"; continue
        o_sim, t_sim = so
        _, recs = replay(ROOT / "logs/real" / f"{stem}.csv", cfg, rn, kin, model)
        pol = [r for r in recs if r is not None and r["grasped"] and not r["latched"]]
        sets = {
            "A_air_over_goal": [r for r in pol if r["obs"][8] >= 0.025 and np.linalg.norm(r["obs"][11:13] - goal) <= 0.012],
            "B_low_near_goal": [r for r in pol if r["obs"][8] < 0.025 and np.linalg.norm(r["obs"][11:13] - goal) <= 0.025],
        }
        entry = {"sim_release_t": round(t_sim, 2), "sim_obs": {k: round(float(v), 4) for k, v in zip(OBS_LABELS, o_sim)}}
        for sname, ticks in sets.items():
            if not ticks:
                entry[sname] = {"n": 0}; continue
            base = [predict_grip(model, r["obs"]) for r in ticks]
            sw = {}
            for g, idx in GROUPS.items():
                vals = []
                for r in ticks:
                    o = r["obs"].copy(); o[idx] = o_sim[idx]
                    vals.append(predict_grip(model, o))
                sw[g] = [round(float(np.median(vals)), 3), int(sum(v <= rn["release_open_thresh"] for v in vals))]
            allv = []
            for r in ticks:
                o = o_sim.copy()
                allv.append(predict_grip(model, o))
            rep = ticks[len(ticks) // 2]
            entry[sname] = {
                "n": len(ticks), "t_range": [round(ticks[0]["t"], 2), round(ticks[-1]["t"], 2)],
                "a_grip_median": round(float(np.median(base)), 3),
                "open_ticks": int(sum(v <= rn["release_open_thresh"] for v in base)),
                "swap_one_group[median,open_ticks]": sw,
                "rep_obs": {k: round(float(v), 4) for k, v in zip(OBS_LABELS, rep["obs"])},
            }
        res[num] = entry
        print(num, json.dumps({k: v for k, v in entry.items() if k != "sim_obs"}, ensure_ascii=False)[:3000], flush=True)
    out = ROOT / "reports/real_inrange/obs_attribution.json"
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print("saved", out)


if __name__ == "__main__":
    main()
