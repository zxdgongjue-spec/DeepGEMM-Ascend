"""B2 reverse repeat. Positive SAVE favors B2. Positive GAP favors EP."""
import csv,sys,statistics as st,math,runpy
from pathlib import Path
ab=Path(sys.argv.pop(1)).resolve()
s=(ab/'b2_mid.py').read_text()
a="[('B1',409),('B2',818)]"
b="with open('comparison.csv','x')"
assert s.count(a)==s.count(b)==1
s=s.replace(a,"[('B2',818),('B1',409)]").replace(b,"data.reverse()\n"+b)
compile(s,'ba.py','exec')
with open('ba.py','x') as f: f.write(s)
runpy.run_path('ba.py',run_name='__main__')
for arm in ['B1','B2']:
    for name in ['dualcol.py','input.asc','b1_input.py','d5_rank.py','N/deep_gemm/include/deep_gemm/fp8_gemm.hpp']:
        p=Path(arm)/'run'/name
        assert (ab/p).read_bytes()==p.read_bytes(),p
def read(path):
    with path.open() as f: rows=list(csv.DictReader(f))
    d={(x['metric'],int(x['seq'])):{k:float(x[k]) for k in ('B1','B2','EP1','EP2')} for x in rows}
    assert len(rows)==len(d)==58 and all(math.isfinite(v) and v>0 for x in d.values() for v in x.values())
    return d
runs=[read(p/'comparison.csv') for p in (ab,Path.cwd())]
with open('paired.csv','x') as f:
    w=csv.writer(f)
    names='AB BA SAVE GAP_DROP B2 EP GAP NEED110'.split()
    w.writerow(['metric','seq',*names])
    for m in ('event','wall'):
        rows=[]
        for i in range(3,32):
            x,y=[d[m,i] for d in runs]
            a,b=[q['B1']-q['B2'] for q in (x,y)]
            v,e,t=[(x[k]+y[k])/2 for k in ('B2','EP2','EP1')]
            row=[a,b,(a+b)/2,(a+b)/2+e-t,v,e,v-e,v-e/1.1]
            w.writerow([m,i,*row])
            rows.append(row)
        print('B2R_US',m,*[f'{k}={st.mean(v):.3f}' for k,v in zip(names,zip(*rows))])
        print('BOTH_WIN_B1',m,sum(min(r[:2])>0 for r in rows),'MEAN_WIN_EP',sum(r[6]<0 for r in rows),'/29')
        print('WORST_GAP',m,sorted([(i,round(r[6],3)) for i,r in enumerate(rows,3)],key=lambda t:-t[1])[:5])
print('G8_B2_REVERSE_PASS')
