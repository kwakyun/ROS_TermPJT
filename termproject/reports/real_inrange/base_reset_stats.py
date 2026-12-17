"""실물 접근 구간(0 ~ 첫 닫힘)에서 commanded 기준 bound 재설정 빈도와 목표/측정 그립점 x 전진 속도."""
import sys, csv, numpy as np
sys.path.insert(0, '.'); sys.path.insert(0, 'reports/real_inrange')
from empty_close_diag import trial_list, rows_of, fq, first_close_idx, load_stack
cfg, model, kin = load_stack()
B = float(cfg['control']['action_base_bound_rad'])
print(f'bound={B} rad')
print('file                          real  t_close resets(n) first_reset_t | gpx_meas@1,2,3,4,5s | gpx_tgt@1,2,3,4,5s | max|tgt-meas| joint')
agg = {'0': [], '1': []}
for tr in trial_list():
    rows = rows_of(tr['path']); ic = first_close_idx(rows)
    resets, first_t, gm, gt, mx = 0, None, {}, {}, np.zeros(5)
    for i in range(1, ic + 1):
        q = fq(rows[i]); pt = fq(rows[i - 1], 'tgt_')
        d = np.abs(pt[:5] - q[:5]); mx = np.maximum(mx, d)
        if d.max() >= B:
            resets += 1; first_t = first_t or float(rows[i]['t'])
        t = float(rows[i]['t'])
        for s in (1, 2, 3, 4, 5):
            if abs(t - s) < 0.026:
                gm[s] = kin.fk(q)['grasp_point'][0]; gt[s] = kin.fk(fq(rows[i], 'tgt_'))['grasp_point'][0]
    g = '1' if tr['first_grasp'] else '0'
    agg[g].append((resets, tr['t_close']))
    jn = ['pan', 'lift', 'elb', 'wfl', 'roll'][int(np.argmax(mx))]
    print(f"{tr['file']:<30} {'grasp' if g=='1' else 'EMPTY'} {tr['t_close']:5.2f} {resets:4d} {first_t if first_t else '-':>6} | " +
          ' '.join(f"{gm.get(s, np.nan):.3f}" for s in (1, 2, 3, 4, 5)) + ' | ' + ' '.join(f"{gt.get(s, np.nan):.3f}" for s in (1, 2, 3, 4, 5)) + f" | {mx.max():.3f} {jn}")
for g in ('0', '1'):
    a = np.array(agg[g]); print('EMPTY' if g == '0' else 'grasp', 'resets median', np.median(a[:, 0]), 'range', a[:, 0].min(), a[:, 0].max())
