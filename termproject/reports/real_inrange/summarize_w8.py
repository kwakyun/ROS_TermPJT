"""W8 hybrid / openloop / sim 요약 (empty_close_diag 산출물 읽기)."""
import csv, collections, numpy as np
D = 'reports/real_inrange/'
rd = lambda n: list(csv.DictReader(open(D + n, encoding='utf-8')))
H = rd('hybrid.csv')
print('== (a) hybrid: 전환 시점(닫힘까지 남은 틱) 별 닫힘 Δ 중앙 [EMPTY / grasp], 실물 Δ 중앙')
by = collections.defaultdict(lambda: collections.defaultdict(list))
for r in H:
    rem = int(r['ic']) - int(r['switch_i'])
    key = 'start(0)' if r['switch_i'] == '0' else (f'ic-{rem}' if rem in (5, 10, 20) else f'abs{r["switch_i"]}')
    by[key][r['grasp']].append((float(r['dx']), float(r['dy']), float(r['t_close']) - float(r['t_close_real']), float(r['parity_pre'])))
for key in ('start(0)', 'abs20', 'abs40', 'abs60', 'abs80', 'ic-20', 'ic-10', 'ic-5'):
    s = []
    for g in ('0', '1'):
        a = np.array(by[key][g]) if by[key][g] else np.zeros((0, 4))
        s.append(f"n={len(a):2d} Δx {np.median(a[:,0]) if len(a) else float('nan'):+6.1f} Δy {np.median(a[:,1]) if len(a) else float('nan'):+6.1f} dt {np.median(a[:,2]) if len(a) else float('nan'):+5.2f} par {a[:,3].max() if len(a) else 0:.3f}")
    print(f'{key:<9} EMPTY {s[0]} | grasp {s[1]}')
for g in ('0', '1'):
    rr = [r for r in H if r['grasp'] == g and r['switch_i'] == '0']
    print('real', 'EMPTY' if g == '0' else 'grasp', 'Δx', np.median([float(r['real_dx']) for r in rr]), 'Δy', np.median([float(r['real_dy']) for r in rr]))
print('\n== (b) 닫힘 틱 개방 루프: base 대비 a_grip, a_dy 변화 중앙')
O = rd('openloop_close.csv')
base = {r['file']: r for r in O if r['probe'] == 'base'}
g2 = collections.defaultdict(list)
for r in O:
    b = base[r['file']]
    g2[(r['probe'], float(r['value']), r['grasp'])].append((float(r['a_grip']), float(r['a_dy']), float(r['a_dx'])))
for g in ('0', '1'):
    bb = [r for r in base.values() if r['grasp'] == g]
    print(('EMPTY' if g == '0' else 'grasp'), 'base a_grip med', np.median([float(r['a_grip']) for r in bb]), 'a_dy med', np.median([float(r['a_dy']) for r in bb]), 'a_dx med', np.median([float(r['a_dx']) for r in bb]))
for k in sorted(g2):
    if k[0] == 'base':
        continue
    a = np.array(g2[k])
    print(f"{k[0]:<14} {k[1]:+7.3f} {'EMPTY' if k[2]=='0' else 'grasp'} a_grip med {np.median(a[:,0]):+.3f} [{a[:,0].min():+.2f},{a[:,0].max():+.2f}] close {np.sum(a[:,0]>0)}/{len(a)} | a_dy med {np.median(a[:,1]):+.3f} | a_dx med {np.median(a[:,2]):+.3f}")
print('\n== (c) sim 재현 (GridEnv, 실제 물리 시작 포즈, 시드 0-4)')
S = rd('sim_repro.csv')
for bias in ('0.0', '0.008'):
    for g in ('0', '1'):
        rr = [r for r in S if r['bias_x'] == bias and r['real_grasp'] == g]
        cl = [r for r in rr if r.get('dx_mm')]
        ec = sum(int(r['empty_close']) for r in rr)
        dx = [float(r['dx_mm']) for r in cl]; dy = [float(r['dy_mm']) for r in cl]; t = [float(r['t']) for r in cl]
        dyt = [float(r['dy_true_mm']) for r in cl]; dxt = [float(r['dx_true_mm']) for r in cl]
        lift_first = None
        print(f"bias {bias} real={'EMPTY' if g=='0' else 'grasp'}: n={len(rr)} success {sum(int(r['success']) for r in rr)} empty_close {ec} lifted {sum(int(r['lifted']) for r in rr)} | "
              f"first-close obsΔx med {np.median(dx):+.1f} [{np.percentile(dx,10):+.1f},{np.percentile(dx,90):+.1f}] obsΔy med {np.median(dy):+.1f} [{np.percentile(dy,10):+.1f},{np.percentile(dy,90):+.1f}] "
              f"trueΔ ({np.median(dxt):+.1f},{np.median(dyt):+.1f}) t med {np.median(t):.2f} Δy>0 {sum(d>0 for d in dy)}/{len(dy)}")
