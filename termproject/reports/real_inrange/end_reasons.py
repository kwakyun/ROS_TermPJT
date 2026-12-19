"""sim_repro*.csv 별 end_reason 분포 (편향 +8 mm 행만)."""
import csv, sys, collections
for fn in sys.argv[1:]:
    S = [r for r in csv.DictReader(open(fn, encoding='utf-8')) if r['bias_x'] == '0.008']
    c = collections.Counter(r['end_reason'] for r in S)
    print(f"{fn.split('/')[-1]:<32} n={len(S)} succ={sum(int(r['success']) for r in S)} empty={sum(int(r['empty_close']) for r in S)} lifted={sum(int(r['lifted']) for r in S)} {dict(c.most_common())}")
