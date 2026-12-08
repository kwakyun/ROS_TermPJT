"""W8 P2 스모크: r1 ideal seed 0..2 를 tick / P1 / P2 로 1회씩."""
import sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import tools.sim_faults as sf
from reports.jitter_fix.eval_faults import SUITES, preset_cfg, jetson_spec
for js in ["tick", "tick,hz=100", "tick,sync=time_interp"]:
    for seed in range(3):
        f = dict(SUITES["ideal"]["faults"]); f["jetson"] = jetson_spec(js)
        t = time.time()
        r = sf.run_episode(run="A_front_v1_r1", which="final", faults=f, adapter_cfg=preset_cfg("raw+chc+freeze"), seed=seed, use_recovery=True)
        print(js, seed, r["success"], r["end_reason"], r["jet_write_tv_rad_s"], r["jet_track_err_mrad"], round(time.time()-t, 1), flush=True)
