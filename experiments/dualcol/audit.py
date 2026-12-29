"""Offline audit. No accelerator or model required."""
import csv
import json
import statistics as st
from pathlib import Path
from collections import Counter

if not __debug__:
    raise SystemExit('Run without -O')
root = Path(__file__).resolve().parent
logs = root / 'evidence'
plans = json.loads((root/'routes.json').read_text())
assert sorted(x['seq'] for x in plans)==list(range(3,32))
active = {}
for plan in plans:
    rows = plan['original_ids']
    assert len(rows)==64 and all(len(row)==8 for row in rows)
    h=Counter(i for row in rows for i in row)
    assert min(h)>=0 and max(h)<256 and max(h.values())<=64
    assert [h[i] for i in range(256)]==plan['hist256']
    active[plan['seq']]=len(h)
for metric in ('event','wall'):
    with (logs/f'g4f_{metric}.csv').open() as f:
        rows=list(csv.DictReader(f))
    assert sorted(int(x['SEQ']) for x in rows)==sorted(active)
    assert all(active[int(x['SEQ'])]==int(x['ACTIVE']) for x in rows)
    ep,dc,pair=[st.mean(float(x[k]) for x in rows) for k in ('EP_US','DC_US','PAIR_US')]
    print(metric,'EP DC PAIR budget extra',*[round(v,3) for v in (ep,dc,pair,ep-pair,dc-pair)])
cases=(5,9,16,19)
variants=('REF','D4','D2')
checks=set()
for line in (logs/'g5_d1.log').read_text().splitlines():
    _,v,s,label,*fields=line.split()
    assert fields[::2]==['DIFF','REL_L2','MAX_ABS','PREFIX_DIFF','COMPACT_DIFF']
    assert all(float(x)==0 for x in fields[1::2])
    checks.add((v,int(s),label))
assert checks=={(v,s,k) for v in variants for s in cases for k in
                ('EAGER_A','EAGER_B','GRAPH_A','GRAPH_B','GRAPH_A_REPEAT')}
times={}
for line in (logs/'g5_d2.log').read_text().splitlines():
    _,v,p,s,k,_,t,*_=line.split()
    times[v,p,int(s),k]=float(t)
assert set(times)=={(v,p,s,k) for v in variants for p in 'AB' for s in cases for k in ('GMM2','PREP','CHAIN')}
for v in variants[1:]:
    diff=[times['REF',p,s,'CHAIN']-times[v,p,s,'CHAIN'] for p in 'AB' for s in cases]
    print(v,'phase P50 wins',sum(x>0 for x in diff),'/8')
print('AUDIT_PASS')
