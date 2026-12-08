"""W8 진단: 한 회차를 Jetson 주기 방식별로 돌려 운반 구간 a_dz 반전·PC 주기당 관절 이동량 변동을 비교."""
import csv, sys, tempfile
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import tools.sim_faults as sf
from reports.jitter_fix.eval_faults import SUITES, preset_cfg, jetson_spec
run, which, preset, suite, seed = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5])
for js in sys.argv[6:]:
    f = dict(SUITES[suite]["faults"]); j = jetson_spec(js)
    if j is not None: f["jetson"] = j
    with tempfile.TemporaryDirectory() as td:
        tp = Path(td) / "t.csv"
        r = sf.run_episode(run=run, which=which, faults=f, adapter_cfg=preset_cfg(preset), seed=seed, trace_path=tp, use_recovery=True)
        rows = list(csv.DictReader(tp.open()))
    q = np.array([[float(x[c]) for c in x if c.startswith("q_")][:4] for x in rows])
    g = np.array([x["grasped_est"] in ("1", "True") for x in rows])
    adz = np.array([float(x["a_dz"]) for x in rows])
    dq = np.diff(q, axis=0)
    # 10 Hz 성분: PC 주기 이동량의 짝/홀 교대 (|dq_k - dq_{k+1}| 평균) 대비 평균 이동
    alt = np.mean(np.abs(dq[1:] - dq[:-1])) / max(np.mean(np.abs(dq)), 1e-9)
    da = np.diff(adz[g]); da = da[np.abs(da) > 0.02]
    rev = int((np.sign(da[1:]) != np.sign(da[:-1])).sum()) if len(da) > 1 else 0
    print(f"{js:32s} {r['end_reason']:18s} steps {len(rows)} carry {g.sum()} adz_rev {rev} alt {alt:.3f} "
          f"tv {r.get('jet_write_tv_rad_s')} rev {r.get('jet_write_rev_s')}", flush=True)
