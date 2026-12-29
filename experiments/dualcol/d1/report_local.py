"""Run inside the D3 measurement directory, after all 29 routes."""
import csv, json, math, statistics as st
from pathlib import Path
if not __debug__:
    raise SystemExit('Assertions required')
plans={p['seq']:p for p in json.loads(Path('routes.json').read_text())}
with open('g4f_event.csv') as f:
    hist={int(p['SEQ']):p for p in csv.DictReader(f)}
assert sorted(hist)==sorted(plans)==list(range(3,32))
arms='g1 g2 pair ref opt1 opt2'.split()
rows=[]
for seq in sorted(plans):
    plan=plans[seq]
    h=hist[seq]
    active=sum(x>0 for x in plan['hist256'])
    assert active==int(h['ACTIVE'])
    data=json.loads(Path(f'd3_s{seq}.json').read_text())
    for metric in ('event','wall'):
        v=data[metric]
        assert set(v)==set(arms)
        assert all(len(a)==36 and all(math.isfinite(x) and x>0 for x in a) for a in v.values())
        m={k:st.median(v[k]) for k in arms}
        row=dict(metric=metric,seq=seq,active=active,max_m=max(plan['hist256']),ep_max=int(h['EP_MAX']),**m)
        row['extra']=m['opt2']-m['pair']
        for k in ['ref','opt1']:
            delta=[x-y for x,y in zip(v[k],v['opt2'])]
            row[k+'_save']=st.median(delta)
            row[k+'_win']=sum(x>0 for x in delta)
        if metric=='event':
            ep=float(h['EP_US'])
            row.update(hist_ep=ep,pair_margin=ep-m['pair'],local_margin=ep-m['opt2'])
        rows.append(row)
with open('local29.csv','w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
for metric in ('event','wall'):
    a=[r for r in rows if r['metric']==metric]
    for k in ('ref','opt1'):
        pct=100*(1-sum(r['opt2'] for r in a)/sum(r[k] for r in a))
        print(metric,k,'TO_OPT2_PCT',round(pct,3),'PAIRED_CASE_WINS',sum(r[k+'_save']>0 for r in a),'/29')
    print(metric,'P50_OPT2_MINUS_PAIR',round(st.median(r['extra'] for r in a),3))
a=rows[::2]
for k in ('pair_margin','local_margin'):
    print('HISTORICAL_ONLY',k,'POSITIVE',sum(r[k]>0 for r in a),'/29','P50',round(st.median(r[k] for r in a),3))
for k in ('g1','g2','pair','extra','opt2'):
    print('CORR_ACTIVE',k,round(st.correlation([r['active'] for r in a],[r[k] for r in a]),3) if len(set(r[k] for r in a))>1 else 'NA')
for r in sorted(a,key=lambda r:r['local_margin'])[:5]:
    print('LOW_MARGIN',r['seq'],*[round(r[k],3) for k in ('active','g1','g2','pair','opt2','local_margin')])
print('D3_ALL_ANALYSIS_PASS')
