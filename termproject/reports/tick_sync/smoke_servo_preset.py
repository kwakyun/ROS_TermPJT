"""W8 A2c: W7 servo_preset 연결 스모크. ideal 프리셋 = 기본 경로 trace 비트 동일, real_fit 프리셋 PC/Jetson 경로 실행."""
import hashlib, sys, tempfile
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import tools.sim_faults as sf
from reports.jitter_fix.eval_faults import SUITES, preset_cfg, jetson_spec
def ep(faults, seed=0):
    with tempfile.TemporaryDirectory() as td:
        tp = Path(td) / "t.csv"
        r = sf.run_episode(run="A_front_v1_r1", which="final", faults=faults, adapter_cfg=preset_cfg("raw+chc+freeze"),
                           seed=seed, trace_path=tp, use_recovery=True)
        return hashlib.sha256(tp.read_bytes()).hexdigest()[:16], r["end_reason"]
base = dict(SUITES["occ_real"]["faults"])
a = ep(base); b = ep({**base, "servo_preset": "ideal"})
print("default", a, "servo_preset=ideal", b, "SAME" if a == b else "DIFF")
j = {**base, "jetson": jetson_spec("tick,hz=100")}
a = ep(j); b = ep({**j, "servo_preset": "ideal"})
print("jetson100 default", a, "ideal", b, "SAME" if a == b else "DIFF")
for name in ("real_fit", "real_fit_db"):
    print(name, "pc", ep(dict(SUITES[name]["faults"])), "jetson100", ep({**SUITES[name]["faults"], "jetson": jetson_spec("tick,hz=100")}))
