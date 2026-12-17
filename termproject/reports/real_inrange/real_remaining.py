"""실물: 실제 큐브 x(오프셋 제거) − 측정 FK 그립점 x, t=3/4/5 s (sim_repro 의 x−gp_x@5s 와 같은 정의)."""
import sys, numpy as np
sys.path.insert(0, '.'); sys.path.insert(0, 'reports/real_inrange')
from empty_close_diag import trial_list, rows_of, fq, load_stack
cfg, model, kin = load_stack()
agg = {True: [], False: []}
for tr in trial_list():
    rows = rows_of(tr['path']); xa = tr['actual'][0]
    v = []
    for s in (3, 4, 5):
        r = min(rows, key=lambda r: abs(float(r['t']) - s))
        v.append((xa - kin.fk(fq(r))['grasp_point'][0]) * 1e3)
    agg[tr['first_grasp']].append(v)
for g in (False, True):
    a = np.array(agg[g]); print('grasp' if g else 'EMPTY', 'n', len(a), 'x_actual − gp_x  @3s/4s/5s median', np.round(np.median(a, 0), 1), ' @5s range', np.round(a[:, 2].min(), 1), np.round(a[:, 2].max(), 1))
