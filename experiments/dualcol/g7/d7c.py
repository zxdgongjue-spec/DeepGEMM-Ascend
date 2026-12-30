"""D7C local rank0 ABBA. Positive save means direct SF is faster."""
import os,sys,json,csv,math,shutil,hashlib
from pathlib import Path
from statistics import mean,median
import d7b

def stage(base,prior,opt):
    d7b.stage(base)
    h=Path('N/deep_gemm/include/deep_gemm/fp8_gemm.hpp')
    p=Path('local_dc.py')
    for f in (h,p,Path('local_test.py')):
        assert f.read_bytes()==(prior/'probe'/f).read_bytes(),f
    if not opt:
        shutil.copyfile(base/'tp8'/h,h)
        shutil.copyfile(base/'frozen'/p,p)
    s=(base/'frozen/local_perf.py').read_text()
    assert s.count('    report(seq,events)')==1 and 'd3_s{seq}.json' in s
    s=s.replace('    report(seq,events)','    # Skip historical G4 CSV reporting only')
    compile(s,'local_perf.py','exec')
    Path('local_perf.py').write_text(s)
    for f in (h,p,Path('local_perf.py')):
        print('SOURCE',f,hashlib.sha256(f.read_bytes()).hexdigest(),flush=True)

def analyze(runs):
    rows=[]
    for metric in ('event','wall'):
        for op in ('g1','g2','pair','opt2'):
            block=[]
            for seq in range(3,32):
                v=[r[seq][metric][op] for r in runs]
                assert all(len(a)==36 and all(math.isfinite(t) and t>0 for t in a) for a in v)
                a,b,c,d=map(median,v)
                row=dict(metric=metric,op=op,seq=seq,ref=(a+d)/2,opt=(b+c)/2,
                         save=((a-b)+(d-c))/2,ab=a-b,ba=d-c,drift=d-a)
                block.append(row)
            rows.extend(block)
            def avg(k): return mean(x[k] for x in block)
            print('D7C_US',metric,op,*[f'{k}={avg(k):.3f}' for k in ('ref','opt','save','ab','ba','drift')],
                  'PCT',round(100*avg('save')/avg('ref'),3),'BOTH_WIN',sum(min(x['ab'],x['ba'])>0 for x in block),'/29')
            if op=='opt2':
                print('WORST',metric,[(x['seq'],round(x['save'],3)) for x in sorted(block,key=lambda x:x['save'])[:5]])
    with open('routes.csv','x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)

def main(base,prior,model,dev):
    root=Path.cwd()
    assert 'G7_D7B_EXACT_PASS 87 DIGESTS 261 GRAPH_CHECKS' in (prior/'controller.log').read_text().splitlines()
    assert (prior/'d7b.py').read_bytes()==Path(d7b.__file__).read_bytes()
    runs=[]
    for name in ('REF_A','OPT_A','OPT_B','REF_B'):
        print('BEGIN',name,flush=True)
        folder=root/name
        folder.mkdir()
        os.chdir(folder)
        src=Path(d7b.__file__).read_text()
        assert src.count("D3_PERF='0'")==1
        ns=dict(__name__='d7c_arm')
        exec(compile(src.replace("D3_PERF='0'","D3_PERF='1'"),'d7c_arm','exec'),ns)
        ns['stage']=lambda path:stage(path,prior,name.startswith('OPT'))
        ns['main'](base,model,dev)
        lines=Path('bench.log').read_text().splitlines()
        assert sum(x.startswith('D3_EXACT ') for x in lines)==174
        runs.append({i:json.loads(Path(f'd3_s{i}.json').read_text()) for i in range(3,32)})
        os.chdir(root)
        print('D7C_ARM_PASS',name,flush=True)
    analyze(runs)
    print('G7_D7C_ABBA_COMPLETE')

if __name__=='__main__':
    if not __debug__: raise RuntimeError('enable assertions')
    main(*(Path(x).resolve() for x in sys.argv[1:4]),sys.argv[4])
