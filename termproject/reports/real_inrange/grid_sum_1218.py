"""Summarize grid1218 results per run: success / empty_close / held_no_open, by diag vs flat and x."""
import csv
import glob
import os
import sys
from collections import defaultdict

base = __import__('os').path.join(__import__('os').path.dirname(__file__), 'grid1218')
runs = sys.argv[1:] or sorted({os.path.basename(d).rsplit("_s", 1)[0] for d in glob.glob(base + "/*_s?") if os.path.isdir(d)})
for run in runs:
    files = glob.glob(f"{base}/{run}_s?/*.csv")
    rows = [r for f in files for r in csv.DictReader(open(f, encoding="utf-8"))]
    if not rows:
        print(run, "no rows"); continue
    k0 = rows[0].keys()
    yk = [k for k in k0 if "yaw" in k][0]
    xk = [k for k in k0 if k in ("x", "start_x")][0]
    agg = defaultdict(lambda: [0, 0, 0, 0])
    for r in rows:
        diag = abs(float(r[yk])) > 30
        far = float(r[xk]) >= 0.30
        for key in [("ALL",), ("DIAG" if diag else "flat", "far" if far else "near")]:
            a = agg[key]; a[0] += 1
            a[1] += r.get("success") in ("True", "1")
            a[2] += r.get("empty_close") in ("True", "1")
            a[3] += r.get("held_no_open") in ("True", "1")
    print(f"== {run}  (n, success, empty_close, held_no_open)")
    for key in sorted(agg):
        n, s, e, h = agg[key]
        print(f"  {'/'.join(key):10s} n={n:3d}  success {s:3d} ({100*s/n:4.0f}%)  empty {e:3d}  held {h:3d}")
