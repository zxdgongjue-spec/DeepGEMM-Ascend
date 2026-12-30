"""G8-A1/A2. Run in a fresh output directory. Dependency counts only, no timing predictions."""
import ast, csv, hashlib, json, shutil, statistics, subprocess, sys
from pathlib import Path
from collections import Counter

def simulate(path):
    plans=json.loads(path.read_text())
    assert sorted(p['seq'] for p in plans)==list(range(3,32))
    rows=[]
    for p in plans:
        x=p['original_ids']
        assert len(x)==64 and all(len(set(t))==len(t)==8 for t in x)
        flat=sum(x,[])
        count=Counter(flat)
        assert min(flat)>=0 and max(flat)<256 and [count[i] for i in range(256)]==p['hist256']
        ids=sorted(count)
        owners={i:{j for j,t in enumerate(x) if i in t} for i in ids}
        hot=sorted(ids,key=lambda i:-count[i])
        single=[i for i in ids if count[i]==1]
        assert len(single)>=16
        freq=Counter(flat.index(i)//8 for i in single)
        clustered=sorted(single,key=lambda i:(-freq[flat.index(i)//8],flat.index(i)//8))[:16]
        seen=set()
        tail=[]
        remaining=set(ids)
        while remaining:
            i=min(remaining,key=lambda e:(len(owners[e]-seen),count[e],e))
            seen.update(owners[i])
            remaining.remove(i)
            tail.append(i)
        greedy=tail[::-1]
        for name,first,rest in [('base',[],ids),('hot',[],hot),('greedy',[],greedy),
                                ('cold_hot',single[:16],hot),('cluster_hot',clustered,hot),
                                ('cluster_greedy',clustered,greedy)]:
            order=first+[i for i in rest if i not in first]
            assert sorted(order)==ids
            perm=[j for i in order for j,v in enumerate(flat) if v==i]
            assert sorted(perm)==list(range(512))
            inv=[0]*512
            for k,j in enumerate(perm):
                inv[j]=k
            assert all(perm[inv[j]]==j for j in range(512))
            rank={i:j for j,i in enumerate(order)}
            last=[max(rank[i] for i in t) for t in x]
            tokens=set.union(*(owners[i] for i in order[:16]))
            rows.append(dict(seq=p['seq'],policy=name,inputs=len(tokens),sources=len({i//8 for i in tokens}),
                ready50=sum(j*2<len(ids) for j in last),ready75=sum(j*4<3*len(ids) for j in last),
                ready875=sum(j*8<7*len(ids) for j in last),order=' '.join(map(str,order))))
    with open('plans.csv','x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    print('POLICY inputs sources ready50 ready75 ready875')
    for policy in dict.fromkeys(r['policy'] for r in rows):
        print(policy,*(round(statistics.mean(r[k] for r in rows if r['policy']==policy),3)
                       for k in ('inputs','sources','ready50','ready75','ready875')))
    print('G8_A2_CPU_PASS',len(rows),'PLANS')

def freeze(r):
    d=r/'DC4-G7-D7-D.TssmxSQV'
    e=r/'DC4-G7-D7-E.hNwxSNED'
    for p,mark in [(d,'G7_D7D_COMPLETE'),(e,'G7_D7E_MID_PASS 320')]:
        assert (p/'exit_code.txt').read_text().strip()=='0'
        assert mark in (p/'controller.log').read_text().splitlines()
        subprocess.run(['sha256sum','--quiet','-c','source.sha256'],cwd=p,check=True)
    run=d/'OPT/run'
    paths=[run/n for n in ['dualcol.py','d5_rank.py','routes.json','N/deep_gemm/include/deep_gemm/fp8_gemm.hpp']]
    assert hashlib.sha256(paths[-1].read_bytes()).hexdigest()=='176cea3ae8d20ba1a28c9a226baa015b5ee5ec1ec60058e812eb85167328143b'
    for p in paths+[d/'comparison.csv',e/'periods.csv']:
        shutil.copyfile(p,p.name)
    for name,p in [('D7D',d),('D7E',e)]:
        for f in ['controller.log','source.sha256']:
            shutil.copyfile(p/f,name+'_'+f)
    with open('comparison.csv') as f:
        data=list(csv.DictReader(f))
    assert len(data)==58 and {(x['metric'],int(x['seq'])) for x in data}=={(m,i) for m in ('event','wall') for i in range(3,32)}
    for m in ('event','wall'):
        subset=[x for x in data if x['metric']==m]
        dc,ep=[statistics.mean(float(x[k]) for x in subset) for k in ('opt','ep_opt')]
        print(m,'DC EP SAVE_FOR_1.10x',round(dc,3),round(ep,3),round(dc-ep/1.1,3))
    print('G8_A1_FREEZE_PASS')
    src=Path('dualcol.py').read_text()
    ops=sorted((n.lineno,ast.unparse(n)) for n in ast.walk(ast.parse(src)) if isinstance(n,ast.Call)
               and ast.unparse(n.func) in ('dist.all_gather_into_tensor','dist.all_to_all_single'))
    assert len(ops)==3
    for line,op in ops:
        print('A3_SITE',line,op)
    for name in ['dualcol.py','d5_rank.py']:
        for j,line in enumerate(Path(name).read_text().splitlines(),1):
            if any(k in line for k in ['input_recv','g5_mid_recv','.recv','replay()', 'graphs[','EXACT_','MID_']):
                print('A3_BUFFER',name,j,line.strip())
    simulate(Path('routes.json'))

if __name__=='__main__':
    if not __debug__: raise RuntimeError('Enable assertions')
    arg=Path(sys.argv[1]).resolve()
    if arg.is_file(): simulate(arg)
    else: freeze(arg)
