"""12/18 정책 약점 집계(docs/47 §1 근거). 실행: termproject/ 에서 python3 reports/real_inrange/weakness_1218.py"""
import statistics as st
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, ".")
import tools.analyze_real_failures_1217 as A  # noqa: E402

A.SESSIONS = A.SESSIONS + [("09", "12/18", 0.008, "1218", ""), ("10", "12/18", 0.008, "1218", ""),
                           ("11", "12/18", 0.008, "1218", ""), ("1043", "12/18 +12", 0.012, "1218", "off"),
                           ("1047", "12/18 +16", 0.016, "1218", "off")]
kin = A.kin_from_cfg()
files = sorted(Path("logs/real").glob("20261217_*_trial*.csv")) + sorted(Path("logs/real").glob("20261218_*_trial*.csv"))
recs = []
for f in files:
    try:
        r = A.analyze(f, kin)
    except Exception:  # noqa: BLE001
        continue
    if r["note"] in ("tilt",) or r["actual"] is None:
        continue
    if r["offset_x"] not in (0.008,):          # baseline config only (+8 mm)
        continue
    recs.append(r)

def region(r):
    x, y, yaw = r["actual"]
    d = abs(yaw) % 90; d = min(d, 90 - d)
    xr = "x<0.295" if x < 0.295 else ("x0.295-0.315" if x < 0.315 else "x>=0.315")
    yr = "|y|<0.025" if abs(y) < 0.025 else "|y|>=0.025"
    return xr, yr, ("diag" if d > 25 else "flat")

CAT = {"완전 성공": "OK", "빈 닫힘": "EMPTY", "첫 빈 닫힘→재파지·시간 초과": "EMPTY", "미개방": "NO_OPEN",
       "늦은 파지·미개방": "NO_OPEN", "닫힘 없음": "NO_CLOSE"}
print(f"trials (+8 mm config): {len(recs)}")
tot = Counter(CAT.get(r["category"], r["category"]) for r in recs)
print("overall:", dict(tot))
for key_i, name in ((0, "x"), (1, "|y|"), (2, "yaw")):
    g = defaultdict(Counter)
    for r in recs:
        g[region(r)[key_i]][CAT.get(r["category"], r["category"])] += 1
    print(f"-- by {name}")
    for k in sorted(g):
        c = g[k]; n = sum(c.values())
        print(f"   {k:14s} n={n:2d}  OK {c['OK']:2d} ({100*c['OK']/n:3.0f}%)  EMPTY {c['EMPTY']:2d}  NO_OPEN {c['NO_OPEN']:2d}  other {n-c['OK']-c['EMPTY']-c['NO_OPEN']}")
g = defaultdict(Counter)
for r in recs:
    x, y, d = region(r)
    g[(x, d)][CAT.get(r["category"], r["category"])] += 1
print("-- x by yaw")
for k in sorted(g):
    c = g[k]; n = sum(c.values())
    print(f"   {k[0]:14s} {k[1]:5s} n={n:2d} OK {c['OK']:2d} ({100*c['OK']/n:3.0f}%) EMPTY {c['EMPTY']:2d} NO_OPEN {c['NO_OPEN']:2d}")
# first-close geometry
for lab, sel in (("success grasps", lambda r: r["closes"] and r["closes"][0]["grasp"] and r["lift"]),
                 ("first-close empty", lambda r: r["closes"] and not r["closes"][0]["grasp"])):
    cs = [r["closes"][0] for r in recs if sel(r)]
    if cs:
        dx = [c["dx_mm"] - 8 for c in cs]; dy = [c["dy_mm"] for c in cs]
        print(f"-- {lab}: n={len(cs)}  short-of-center x median {st.median(dx):+.1f} (range {min(dx):+.0f}..{max(dx):+.0f}) mm,"
              f"  dy median {st.median(dy):+.1f} (range {min(dy):+.0f}..{max(dy):+.0f}), dy>0 {sum(d > 0 for d in dy)}/{len(dy)}")
# second chances
emp = [r for r in recs if r["closes"] and not r["closes"][0]["grasp"]]
print(f"-- after first empty close: later success {sum(r['category']=='완전 성공' for r in emp)}/{len(emp)}")
lift = [r for r in recs if r["lift"]]
print(f"-- once lifted: success {sum(r['category']=='완전 성공' for r in lift)}/{len(lift)}, no-open {sum(CAT.get(r['category'])=='NO_OPEN' for r in lift)}")
# by y sign and by date
for name, keyf in (("y sign", lambda r: "y<-0.025" if r["actual"][1] < -0.025 else ("y>+0.025" if r["actual"][1] > 0.025 else "|y|<=0.025")),
                   ("date", lambda r: r["file"][:8])):
    g = defaultdict(Counter)
    for r in recs:
        g[keyf(r)][CAT.get(r["category"], r["category"])] += 1
    print(f"-- by {name}")
    for k in sorted(g):
        c = g[k]; n = sum(c.values())
        print(f"   {k:12s} n={n:2d} OK {c['OK']:2d} ({100*c['OK']/n:3.0f}%) EMPTY {c['EMPTY']:2d} NO_OPEN {c['NO_OPEN']:2d}")
