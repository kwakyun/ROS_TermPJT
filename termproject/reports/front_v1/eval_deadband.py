"""[W4] env 경로 서보 불감대 내성: sim.joint_deadband_rad = joint_db_day2 관절값(tools/analyze_place_release.py)
으로 각 run 을 seed 0~9 실행. 러너 보정·카메라 결함은 넣지 않는다(정책 자체의 불감대 강건성만 분리).
  python reports/front_v1/eval_deadband.py A_front_v1:final A_front_v1:best A_sym_horiz_p90:final ...
"""
import copy, json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from pickplace.env import PickPlaceEnv
from tools.release_repro import load_run

DB = [0.015, 0.030, 0.040, 0.015, 0.015, 0.0]
res = {}
for rw in sys.argv[1:]:
    run, which = rw.split(":")
    cfg, model = load_run(run, which)
    cfg = copy.deepcopy(cfg); cfg.setdefault("sim", {})["joint_deadband_rad"] = DB
    env = PickPlaceEnv(config=cfg)
    rows = []
    for seed in range(10):
        obs, info = env.reset(seed=seed); done = False
        while not done:
            a, _ = model.predict(obs, deterministic=True)
            obs, _, te, tr, info = env.step(a); done = te or tr
        rows.append((seed, info["end_reason"], round(info["sim_time"], 1)))
    ok = sum(r[1] == "success" for r in rows)
    res[rw] = {"success": ok, "episodes": rows}
    print(rw, f"{ok}/10", rows, flush=True)
out = ROOT / "reports" / "front_v1" / "deadband_env.json"
old = json.loads(out.read_text()) if out.exists() else {}
old.update(res); out.write_text(json.dumps(old, indent=1))
