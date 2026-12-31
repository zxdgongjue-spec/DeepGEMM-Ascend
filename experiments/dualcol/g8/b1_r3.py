"""Run B1-R2 in reverse order and compare with the frozen AB results."""
import csv,sys,math,statistics as st,runpy
from pathlib import Path
ab=Path(sys.argv.pop(1)).resolve()
src=(ab/'b1_input_tp8.py').read_text()
a="for arm in ('HCCL','DIRECT'):"
b="for m in ('event','wall'):"
assert src.count(a)==src.count(b)==1
src=src.replace(a,"for arm in ('DIRECT','HCCL'):").replace(b,"data.reverse()\n"+b)
compile(src,'b1_input_tp8.py','exec')
with open('b1_input_tp8.py','x') as f: f.write(src)
runpy.run_path('b1_r2.py',run_name='__main__')
def read(p,arm):
    with (p/arm/'routes.csv').open() as f: rows=list(csv.DictReader(f))
    d={(x['metric'],int(x['seq'])):(float(x['opt2']),float(x['ep'])) for x in rows}
    assert len(rows)==len(d)==58 and all(math.isfinite(v) and v>0 for t in d.values() for v in t)
    return d
for arm in ('DIRECT','HCCL'):
    for name in ['dualcol.py','d5_rank.py','N/deep_gemm/include/deep_gemm/fp8_gemm.hpp']+(['input.asc','b1_input.py'] if arm=='DIRECT' else []):
        p=Path(arm)/'run'/name
        assert p.read_bytes()==(ab/p).read_bytes(),p
groups=[read(p,arm) for p in (ab,Path.cwd()) for arm in ('HCCL','DIRECT')]
with open('paired.csv','x') as f:
    w=csv.writer(f)
    w.writerow(['metric','seq','save_ab','save_ba','mean_save','gap_drop','direct_minus_ep','both_win'])
    for m in ('event','wall'):
        rows=[]
        for i in range(3,32):
            (h,e),(d,g),(j,k),(v,u)=[x[m,i] for x in groups]
            a,b=h-d,j-v
            row=[a,b,(a+b)/2,(a+b+g-e+u-k)/2,(d-g+v-u)/2,int(min(a,b)>0)]
            w.writerow([m,i,*row])
            rows.append(row)
        print('R3_US',m,'AB BA SAVE GAP_DROP DIRECT_MINUS_EP',*[round(st.mean(c),3) for c in list(zip(*rows))[:5]],'BOTH_WIN',sum(x[-1] for x in rows),'/29')
print('G8_B1_R3_PASS')
