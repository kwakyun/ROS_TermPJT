"""W7: 재생 obs CSV(replay/*_obs.csv)에서 파지 후 정책 a_grip 최소값·하강 회수·하강 시 추정 x 변화 요약."""
import csv, glob, os
import numpy as np
base = os.path.dirname(os.path.abspath(__file__))
for p in sorted(glob.glob(os.path.join(base, "replay", "*_obs.csv"))):
    rows = [r for r in csv.DictReader(open(p, encoding="utf-8"))]
    g = [r for r in rows if r["grasped"] == "1" and r["latched"] == "0"]
    if not g:
        continue
    pg = np.array([float(r["rep_policy_grip"]) for r in g])
    z = np.array([float(r["gp_z"]) for r in g]); ex = np.array([float(r["est_x"]) for r in g])
    gx = np.array([float(r["gp_x"]) for r in g]); t = np.array([float(r["t"]) for r in g])
    # 하강 이벤트: z 가 25 mm 위에서 아래로 내려가는 순간, 직전 0.5 s(z>=25) 추정 x 중앙 vs 이후 0.5 s(z<25) 추정 x 중앙
    ev = []
    for i in range(1, len(z)):
        if z[i - 1] >= 0.025 > z[i] and np.hypot(ex[i] - 0.39, 0) < 0.035:
            pre = (t >= t[i] - 0.5) & (t < t[i]) & (z >= 0.025)
            post = (t >= t[i]) & (t < t[i] + 0.5) & (z < 0.025)
            if pre.any() and post.any():
                ev.append((round(t[i], 2), round(float(np.median(ex[pre])), 4), round(float(np.median(ex[post])), 4),
                           round(float(np.median(gx[pre])), 4), round(float(np.median(gx[post])), 4)))
    print(os.path.basename(p)[:30], f"min_grip_after_grasp={pg.min():+.3f} at z={z[pg.argmin()]*1000:.0f}mm est={ex[pg.argmin()]:.4f}",
          f"ticks<=-0.15:{int((pg<=-0.15).sum())}")
    for e in ev:
        print("   descend t=%s est_x pre/post %s -> %s (d=%+.1fmm) | gp_x %s -> %s (d=%+.1fmm)" % (e[0], e[1], e[2], (e[2]-e[1])*1000, e[3], e[4], (e[4]-e[3])*1000))
