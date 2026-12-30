"""C1D offline audit. Run from a fresh output directory with two C1C roots."""
import csv, json, math, statistics as st, sys
from pathlib import Path

def audit(roots):
    assert len(set(roots))==2 and len(roots)==2
    folders=[]
    for root in roots:
        for label in ('REF_A','OPT_A','OPT_B','REF_B'):
            arm=root/label
            p,=arm.glob('DC4-G6-D1.*')
            assert (p/'exit_code.txt').read_text().strip()=='0'
            lines=(p/'bench.log').read_text().splitlines()
            dig=[x for x in lines if x.startswith('G7_DIGEST ')]
            assert len(dig)==87 and sum(x.startswith('LOCAL_EXACT ') for x in lines)==261
            routes=json.loads((arm/'routes.json').read_text())
            if not folders:
                gold=dig
                plans=routes
            assert dig==gold and routes==plans,arm
            folders.append(p)
    rows=[]
    for plan in sorted(plans,key=lambda x:x['seq']):
        i=plan['seq']
        h=plan['hist256']
        assert len(h)==256 and sum(h)==512
        r=dict(seq=i,active=sum(x>0 for x in h),max_m=max(h))
        data=[json.loads((p/f'd3_s{i}.json').read_text()) for p in folders]
        for m in ('event','wall'):
            for k in ('g1','g2','pair','opt2'):
                vals=[x[m][k] for x in data]
                assert all(len(v)==36 and all(math.isfinite(y) and y>0 for y in v) for v in vals)
                t=list(map(st.median,vals))
                key=m+'_'+k
                delta=[t[a]-t[b] for a,b in ((0,1),(3,2),(4,5),(7,6))]
                r[key+'_opt']=st.mean(t[j] for j in (1,2,5,6))
                r[key+'_save']=st.mean(delta)
                r[key+'_wins']=sum(x>0 for x in delta)
                for j,x in enumerate(delta): r[key+'_d'+str(j+1)]=x
        rows.append(r)
    assert [r['seq'] for r in rows]==list(range(3,32))
    with open('routes_c1d.csv','x') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for k in ('event_g1','event_g2','event_pair','event_opt2','wall_opt2'):
        print(k,'SAVE_US',round(st.mean(r[k+'_save'] for r in rows),3),
              'WIN_4_OF_4',sum(r[k+'_wins']==4 for r in rows),
              'NONPOSITIVE_MEAN',[r['seq'] for r in rows if r[k+'_save']<=0])
    print('SEQ ACTIVE MAX_M G2_SAVE PAIR_SAVE LOCAL_SAVE LOCAL_WINS LOCAL_US HIST_EP_MINUS_LOCAL')
    for r in sorted(rows,key=lambda x:x['event_opt2_save']):
        i=r['seq']
        ep={5:147.659,9:126.602,16:117.650}.get(i)
        local=r['event_opt2_opt']
        print(i,r['active'],r['max_m'],*(round(r['event_'+k+'_save'],3) for k in ('g2','pair','opt2')),
              r['event_opt2_wins'],round(local,3),round(ep-local,3) if ep else '-')
    print('G7_C1D_OFFLINE_PASS')

if __name__=='__main__':
    if not __debug__: raise RuntimeError('Enable assertions')
    audit([Path(p).resolve() for p in sys.argv[1:]])
