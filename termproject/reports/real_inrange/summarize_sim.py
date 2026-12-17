"""sim_repro*.csv 요약: 실물 빈 닫힘 포즈 / 파지 포즈 별 빈 닫힘·성공·첫 닫힘 Δ·닫힘 시각·t=5 s 그립점 x 잔여 거리."""
import csv, sys, numpy as np
for fn in sys.argv[1:]:
    S = list(csv.DictReader(open(fn, encoding='utf-8')))
    print('==', fn)
    for bias in sorted({r['bias_x'] for r in S}):
        for g in ('0', '1'):
            rr = [r for r in S if r['bias_x'] == bias and r['real_grasp'] == g]
            cl = [r for r in rr if r.get('dx_mm')]
            f = lambda k: np.array([float(r[k]) for r in cl])
            rem = np.array([float(r['x']) - float(r['gpx5']) for r in rr if r.get('gpx5')]) * 1e3
            dx, dy, t = f('dx_mm'), f('dy_mm'), f('t')
            print(f"bias {bias} real={'EMPTY' if g=='0' else 'grasp'}: n={len(rr)} succ {sum(int(r['success']) for r in rr)} empty_close {sum(int(r['empty_close']) for r in rr)} | "
                  f"obsΔx med {np.median(dx):+.1f} [p10 {np.percentile(dx,10):+.1f}, p90 {np.percentile(dx,90):+.1f}] obsΔy med {np.median(dy):+.1f} [p10 {np.percentile(dy,10):+.1f}, p90 {np.percentile(dy,90):+.1f}] "
                  f"t med {np.median(t):.2f} [max {t.max():.2f}] | x−gp_x@5s med {np.median(rem):+.1f} mm")
