"""sweep_rollout.csv 요약: 항목별 (롤아웃 닫힘 Δ − base Δ) 중앙/범위, 빈 닫힘/성공 분리."""
import csv, collections, numpy as np, sys
rows = list(csv.DictReader(open('reports/real_inrange/sweep_rollout.csv', encoding='utf-8')))
base = {r['file']: r for r in rows if r['probe'] == 'base'}
g = collections.defaultdict(list)
for r in rows:
    if r['probe'] in ('base', 'dq_rollout_minus_real') or not r['dy_mm'] or r['dy_mm'] == 'nan':
        continue
    b = base[r['file']]
    g[(r['probe'], r['value'])].append((int(r['grasp']), float(r['dx_mm']) - float(b['dx_mm']), float(r['dy_mm']) - float(b['dy_mm']), float(r['t']) - float(b['t'])))
print('probe value | n | dΔx med [min,max] | dΔy med [min,max] | dt med')
for k, v in sorted(g.items(), key=lambda kv: (kv[0][0], float(kv[0][1]))):
    a = np.array(v)
    print(f"{k[0]:<22} {float(k[1]):+7.3f} | {len(a):2d} | {np.median(a[:,1]):+6.1f} [{a[:,1].min():+6.1f},{a[:,1].max():+6.1f}] | {np.median(a[:,2]):+6.1f} [{a[:,2].min():+6.1f},{a[:,2].max():+6.1f}] | {np.median(a[:,3]):+.2f}")
# base: rollout vs real
for lab, sel in (('EMPTY', '0'), ('grasp', '1')):
    bb = [r for r in base.values() if r['grasp'] == sel]
    print(lab, 'n', len(bb), 'rollout Δx med', np.median([float(r['dx_mm']) for r in bb]), 'Δy med', np.median([float(r['dy_mm']) for r in bb]), 't med', np.median([float(r['t']) for r in bb]))
dq = [r for r in rows if r['probe'] == 'dq_rollout_minus_real']
for lab, sel in (('EMPTY', '0'), ('grasp', '1')):
    m = np.array([[float(r[f'dq_{n}']) for n in ('shoulder_pan','shoulder_lift','elbow_flex','wrist_flex','wrist_roll')] for r in dq if r['grasp'] == sel])
    print(lab, 'q_rollout−q_real at close (pan lift elbow wflex roll) median', np.round(np.median(m, 0), 3))
