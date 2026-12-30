"""G7 D6A. Audit D5 rank sensitivity and compare historical G3 local controls.
Rank timing spreads cannot isolate collective duration or synchronized stalls.
"""
import csv,json,sys,math
from pathlib import Path
from statistics import median,mean

def checked(v,n):
    if len(v)!=n or not all(math.isfinite(x) and x>0 for x in v):
        raise ValueError('invalid samples')
    return v

def main(d,g):
    if 'G7_D5_COMPLETE' not in (d/'controller.log').read_text().splitlines():
        raise ValueError('D5 incomplete')
    with (d/'routes.csv').open() as f:
        saved={(int(t['seq']),t['metric']):t for t in csv.DictReader(f)}
    dirs=[]
    for arm in ('G2_A','G2_B'):
        p,=(g/arm).glob('DC4-G6-D1.*/d3_s3.json')
        dirs.append(p.parent)
    rows=[]
    for m in ('event','wall'):
        part=[]
        slow={a:[0.0]*8 for a in ('ep','opt2')}
        for seq in range(3,32):
            raw=[json.loads((d/f'run/s{seq}_r{i}.json').read_text())[m] for i in range(8)]
            local=mean(median(checked(json.loads((p/f'd3_s{seq}.json').read_text())[m]['opt2'],36)) for p in dirs)
            row=dict(metric=m,seq=seq,local_g3=local)
            for a in ('ep','ref','opt1','opt2'):
                batches=list(zip(*(checked(t[a],32) for t in raw)))
                row[a]=median(map(max,batches))
                if abs(row[a]-float(saved[seq,m][a]))>1e-6:
                    raise ValueError((seq,m,a,'D5 mismatch'))
                if a in slow:
                    row[a+'_mid']=median(map(median,batches))
                    row[a+'_spread']=median(max(b)-min(b) for b in batches)
                    for b in batches:
                        hi=max(b)
                        for i,t in enumerate(b):
                            if t==hi:
                                slow[a][i]+=1/b.count(hi)
            gap=row['opt2']-row['ep']
            mid=row['opt2_mid']-row['ep_mid']
            row.update(gap=gap,mid_gap=mid,max_effect=gap-mid,
                       ref_save=row['ref']-row['opt2'],opt1_save=row['opt1']-row['opt2'],
                       budget=row['ep']-local,cross_run=row['opt2']-local)
            part.append(row)
        rows.extend(part)
        for k in list(part[0])[2:]:
            print(m,k,round(mean(t[k] for t in part),3))
        for a,v in slow.items():
            print(m,a,'MAX_RANK_PCT',[round(100*x/sum(v),2) for x in v])
        print(m,'OPT2_WIN_VS_REF',sum(t['ref_save']>0 for t in part),'MID_WIN_VS_EP',sum(t['mid_gap']<0 for t in part))
        for t in sorted(part,key=lambda x:x['gap'],reverse=True)[:5]:
            print(m,'WORST',t['seq'],'GAP',round(t['gap'],3),'MAX_EFFECT',round(t['max_effect'],3))
    with open('d6a.csv','x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    print('G7_D6A_OFFLINE_PASS')

if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
