"""D6C: offline accounting of the two inter-GMM windows in G7 D6B.

Times in microseconds. CSV kernel unions exclude waits and model control.
Communication track is a separate overlay, never added to kernel duration.
Anonymous AIV tasks are never automatically identified as collectives.
"""
import csv
import json
import re
import sys
from collections import Counter
from decimal import Decimal as D
from pathlib import Path
from statistics import mean, median

def require(ok, what):
    if not ok:
        raise ValueError(what)

def classify(name):
    k = re.sub('[^a-z0-9]', '', name.lower())
    for needle, label in (
        ('fp8gemmimpl','GMM'), ('g6dispatch','DISPATCH'), ('g6combine','COMBINE'),
        ('allgather','AG'), ('alltoall','A2A'), ('aivkernel','AIV'),
        ('scatter','SCATTER'), ('indexcopy','SCATTER'), ('transpose','LAYOUT'),
        ('permute','LAYOUT'), ('slice','LAYOUT'), ('cast','COPY'), ('copy','COPY'),
        ('wait','CTRL'), ('record','CTRL'), ('notify','CTRL'), ('modelexecute','CTRL')):
        if needle in k:
            return label
    return 'OTHER'

def union(spans):
    end = None
    total = 0.0
    for a,b in sorted(spans):
        total += b-a if end is None else max(0.,b-max(a,end))
        end = b if end is None else max(end,b)
    return total

def kernels(p):
    with p.open(encoding='utf-8-sig') as f:
        rd = csv.DictReader(f)
        def col(*names):
            return next(k for k in rd.fieldnames if k.strip().lower().replace(' ','') in names)
        n = col('name','opname','kernelname')
        t = col('starttime(us)','starttime(μs)')
        u = col('duration(us)','duration(μs)')
        rows = sorted((D(x[t].strip()),D(x[u].strip()),x[n]) for x in rd)
    g = [(t,d,k) for t,d,k in rows if 'fp8_gemm_impl' in k]
    require(len(g)==20 and all(tag in k for (_,_,k),tag in zip(g,['Lj512ELj6144E','Lj768ELj2048E']*10)),p)
    origin = g[0][0]
    def normalize(data):
        return [(float(t-origin),float(t+d-origin),k) for t,d,k in data]
    return normalize(g),normalize(rows)

def overlay(folder, g):
    obj = json.loads((folder/'trace_view.json').read_text(encoding='utf-8-sig'),parse_float=D)
    ev = obj if isinstance(obj,list) else obj['traceEvents']
    proc = {str(e['pid']):e['args']['name'] for e in ev if e.get('name')=='process_name'}
    events = [(D(str(e['ts'])),D(str(e['dur'])),str(e.get('name','')),proc.get(str(e.get('pid')),''))
              for e in ev if e.get('ph')=='X' and 'dur' in e]
    anchors = sorted(t for t,d,k,lane in events if 'fp8_gemm_impl' in k and 'ascend hardware' in lane.lower())
    if len(anchors)!=20:
        return [],'ANCHORS_'+str(len(anchors))
    t0 = anchors[0]
    if max(abs(float(t-t0)-a) for t,(a,_,_) in zip(anchors,g))>0.6:
        return [],'CLOCK_REVIEW'
    comm = [(float(t-t0),float(t+d-t0),k) for t,d,k,lane in events
            if 'communication' in lane.lower() and classify(k) in ('AG','A2A')]
    return comm,('ALIGNED' if comm else 'NO_NAMED_OPS')

def clip(rows, lo, hi):
    return sorted((max(a,lo),min(b,hi),k) for a,b,k in rows if min(b,hi)>max(a,lo))

def window(rows, comm, lo, hi):
    require(hi>lo,(lo,hi))
    tasks = [(a,b,k) for a,b,k in clip(rows,lo,hi) if classify(k) not in ('CTRL','GMM')]
    ops = clip(comm,lo,hi)
    def busy(items):
        return union((a,b) for a,b,k in items)
    vals = dict(span=hi-lo, kernel=busy(tasks), uncovered=hi-lo-busy(tasks))
    for group in ('AIV','DISPATCH','COMBINE','LAYOUT','SCATTER','COPY','AG','A2A','OTHER'):
        vals[group] = busy([q for q in tasks if classify(q[2])==group])
    aiv = [(a,b) for a,b,k in tasks if classify(k)=='AIV']
    for j in range(2):
        vals['aiv'+str(j+1)+'_of_two'] = aiv[j][1]-aiv[j][0] if len(aiv)==2 else None
    vals['kernel_overlap'] = sum(b-a for a,b,k in tasks)-vals['kernel']
    for tag in ('AG','A2A'):
        named = [q for q in ops if classify(q[2])==tag]
        vals['trace_'+tag] = busy(named) if named else None
    return vals,tasks,ops

def main(root):
    require((root/'exit_code.txt').read_text().strip()=='0','D6B exit')
    require('G7_D6B_COMPLETE' in (root/'controller.log').read_text().splitlines(),'D6B marker')
    with (root/'periods.csv').open() as f:
        baseline = {(int(t['seq']),int(t['rank'])):t for t in csv.DictReader(f)}
    require(len(baseline)==40,'periods')
    rows = []
    status = Counter()
    patterns = Counter()
    with open('timeline.csv','x',newline='') as f:
        w = csv.writer(f)
        w.writerow(['seq','rank','cycle','phase','source','offset_us','duration_us','class','name'])
        for seq in (4,5,9,16,26):
            for rank in range(8):
                p, = (root/f'run/trace_s{seq}_r{rank}').rglob('kernel_details.csv')
                g,tasks = kernels(p)
                comm,state = overlay(p.parent,g)
                status[state]+=1
                for phase,j in [('MID',0),('TAIL_HEAD',1)]:
                    block = []
                    for i in range(1,9):
                        lo,hi = g[2*i+j][1],g[2*i+j+1][0]
                        v,k,c = window(tasks,comm,lo,hi)
                        block.append(v['span'])
                        rows.append(dict(seq=seq,rank=rank,cycle=i,phase=phase,**v))
                        for src,items in [('CSV',k),('TRACE',c)]:
                            pattern = ' '.join(classify(name) for a,b,name in items)
                            patterns[phase,src,pattern or 'NONE']+=1
                            for a,b,name in items:
                                w.writerow([seq,rank,i,phase,src,round(a-lo,5),round(b-a,5),classify(name),name])
                    require(abs(mean(block)-float(baseline[seq,rank][phase]))<1e-5,(seq,rank,phase))
    with open('windows.csv','x',newline='') as f:
        w = csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    print('TRACE_STATUS',dict(status))
    for phase in ('MID','TAIL_HEAD'):
        group = [r for r in rows if r['phase']==phase]
        require(len(group)==320,'windows')
        for src in ('CSV','TRACE'):
            for (ph,s,pat),n in patterns.most_common():
                if (ph,s)==(phase,src) and n>=5:
                    print('ORDER',phase,src,n,pat[:180])
        for key in list(group[0])[4:]:
            v = [r[key] for r in group if r[key] is not None]
            if v and max(v)>0.0001:
                print('WINDOW',phase,key,'N',len(v),'MEAN',round(mean(v),3),'P50',round(median(v),3))
        for seq in (4,5,9,16,26):
            part = [r for r in group if r['seq']==seq]
            print('SEQ',seq,phase,*[f'{k}={mean(r[k] for r in part):.3f}' for k in
                  ('span','kernel','uncovered','AIV','LAYOUT','SCATTER','COPY','OTHER')])
        if phase=='MID':
            ag = sum(r['trace_AG'] is not None for r in group)
        else:
            double = sum(r['trace_AG'] is not None and r['trace_A2A'] is not None for r in group)
    print('NAMED_COVERAGE MID_AG',ag,'TAIL_AG_AND_A2A',double,'/320')
    print('G7_D6C_WINDOWS_PASS 40 FILES 640 WINDOWS')

if __name__=='__main__':
    main(Path(sys.argv[1]))
