"""traj_compare.csv: 0.5 s 간격 실물 vs 이상 롤아웃 Δx, Δy, gpz, a_dx, a_dy, a_grip (EMPTY / grasp 중앙)."""
import csv, collections, numpy as np
R = list(csv.DictReader(open('reports/real_inrange/traj_compare.csv', encoding='utf-8')))
for g in ('0', '1'):
    print('==', 'EMPTY' if g == '0' else 'grasp', ' (t: real | ideal) — 중앙값')
    print('  t   | Δx  Δy  gpz  a_dx  a_dy  a_grip | Δx  Δy  gpz  a_dx  a_dy  a_grip')
    for t in np.arange(1.0, 7.01, 0.5):
        out = []
        for src in ('real', 'ideal'):
            v = [r for r in R if r['grasp'] == g and r['src'] == src and abs(float(r['t']) - t) < 0.051]
            if v:
                m = np.median(np.array([[float(r[k]) for k in ('dx', 'dy', 'gpz', 'a_dx', 'a_dy', 'a_grip')] for r in v]), 0)
                out.append(f"{m[0]:+5.1f} {m[1]:+5.1f} {m[2]:5.1f} {m[3]:+.2f} {m[4]:+.2f} {m[5]:+.2f} (n{len(v)})")
            else:
                out.append(' ' * 40)
        print(f'{t:4.1f} | ' + ' | '.join(out))
