"""Reduce simultaneous rank samples first, then report per-route ABBA results."""
import csv
import json
import math
import statistics as st
import sys
from pathlib import Path

base=Path(sys.argv[1])
def reduce_run(name,seq):
    rows=[json.loads((base/name/f's{seq}_r{i}.json').read_text()) for i in range(8)]
    out={}
    for metric in ('event','wall'):
        out[metric]={}
        for path in ('ep','dc','pair'):
            data=[row[metric][path] for row in rows]
            if not all(len(x)==30 and all(math.isfinite(t) and t>0 for t in x) for x in data):
                raise ValueError((name,seq,metric,path))
            out[metric][path]=st.median(map(max,zip(*data)))
    return out

results=[]
for seq in range(3,32):
    runs=[reduce_run(n,seq) for n in ('REF_A','OPT_A','OPT_B','REF_B')]
    for m in ('event','wall'):
        a,b,c,d=[x[m] for x in runs]
        row=dict(metric=m,seq=seq)
        for path in ('ep','dc','pair'):
            row['ref_'+path]=(a[path]+d[path])/2
            row['opt_'+path]=(b[path]+c[path])/2
        row['save_a']=a['dc']-b['dc']
        row['save_b']=d['dc']-c['dc']
        row['save']=row['ref_dc']-row['opt_dc']
        row['ep_drift']=row['opt_ep']-row['ref_ep']
        results.append(row)
with (base/'comparison.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=results[0])
    w.writeheader()
    w.writerows(results)
for m in ('event','wall'):
    rows=[x for x in results if x['metric']==m]
    def mean(k):
        return st.mean(r[k] for r in rows)
    print(m,'save_us',mean('save'),'EP_drift_us',mean('ep_drift'),
          'reduction_pct',100*mean('save')/mean('ref_dc'),
          'speedup_vs_EP',mean('opt_ep')/mean('opt_dc'),
          'wins',sum(x['save']>0 for x in rows),
          'both_wins',sum(min(x['save_a'],x['save_b'])>0 for x in rows))
