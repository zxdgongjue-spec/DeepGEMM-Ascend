"""C4G3 single-device ABBA. A=C4D alias, B=C4G2 explicit row SFA."""
import csv, hashlib, json, math, os, shutil, subprocess, sys
from pathlib import Path
from statistics import median, mean

def digest(p):
    assert (p/'exit_code.txt').read_text().strip()=='0'
    lines=(p/'bench.log').read_text().splitlines()
    h=[x for x in lines if x.startswith('G7_DIGEST ')]
    assert len(h)==87 and len(set(h))==87 and sum(x.startswith('LOCAL_EXACT ') for x in lines)==261
    return h

def analyze(runs):
    results=[]
    for metric in ('event','wall'):
        for op in ('g1','g2','pair','opt2'):
            def val(sample):
                v=sample[metric][op]
                assert len(v)==36 and all(math.isfinite(x) and x>0 for x in v)
                return median(v)
            block=[]
            for i in range(3,32):
                a,b,c,d=[val(run[i]) for run in runs]
                ref,opt=(a+d)/2,(b+c)/2
                row=dict(metric=metric,op=op,seq=i,ref=ref,opt=opt,ab=b-a,ba=c-d,
                         drift=d-a,delta=opt-ref,pct=100*(opt/ref-1))
                block.append(row)
            results.extend(block)
            def avg(k): return mean(r[k] for r in block)
            pct=100*(avg('opt')/avg('ref')-1)
            print('G3_US',metric,op,'C4D',round(avg('ref'),3),'G2',round(avg('opt'),3),
                  'DELTA_AB',round(avg('ab'),3),'DELTA_BA',round(avg('ba'),3),
                  'REF_DRIFT',round(avg('drift'),3),'REGRESSION_PCT',round(pct,3))
            if op=='opt2':
                worst=max(block,key=lambda r:r['pct'])
                print('WORST',metric,worst['seq'],round(worst['pct'],3),'PCT')
                ok=(pct<=1 and max(avg('ab'),avg('ba'))<=0.02*avg('ref')
                    and abs(avg('drift'))<=0.02*avg('ref'))
                print('G3_SCREEN',metric,'PASS' if ok else 'REVIEW')
    with open('routes.csv','x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(results[0]))
        w.writeheader()
        w.writerows(results)

def verify_runner(ref,opt):
    anchor=b'mkdir N jit cache tmp'
    extra=b'cp "$results"/dc_row_v1*.so .'
    assert ref.count(anchor)==1 and extra not in ref, "unexpected REF runner"
    expected=ref.replace(anchor,anchor+b'\n'+extra)
    assert opt==expected, "unexpected G2 d1/run.sh delta"

def main():
    ref,g2,b,c,model,dev=sys.argv[1:]
    assert len(dev)==1 and dev in '01234567'
    ref,g2=Path(ref).resolve(),Path(g2).resolve()
    opt=g2/'dualcol'
    old,=ref.glob('DC4-G6-D1.*')
    new,=g2.glob('DC4-G6-D1.*')
    gold=digest(old)
    assert gold==digest(new)
    so,=g2.glob('dc_row_v1*.so')
    assert so.read_bytes()==(new/so.name).read_bytes()
    for p in ('d1/local_perf.py','d1/generate.py','dualcol.py','scheduler.hpp','epilogue.hpp','routes.json'):
        assert (ref/p).read_bytes()==(opt/p).read_bytes(),p
    verify_runner((ref/'d1/run.sh').read_bytes(),(opt/'d1/run.sh').read_bytes())
    print("G3_RUNNER_DELTA_PASS",flush=True)
    assert (opt/'fp8_gemm.hpp').read_text()=='#define DC_ROW_SFA_V1 1\n'+(ref/'fp8_gemm.hpp').read_text()
    env=dict(os.environ,D1_LOCAL_DEV=dev,D1_ALL='1',D3_PERF='1',D1_PREP_ONLY='0')
    runs=[]
    for name,base in [('REF_A',ref),('G2_A',opt),('G2_B',opt),('REF_B',ref)]:
        root=Path.cwd()/name
        root.mkdir()
        print('BEGIN',name,flush=True)
        src=root/'dualcol'
        shutil.copytree(base,src,ignore=shutil.ignore_patterns('DC4-G6-D1.*','__pycache__'))
        if base==opt: shutil.copy2(so,root)
        subprocess.run(['bash',str(src/'d1/run.sh'),str(root),b,c,model],env=env,check=True)
        run,=root.glob('DC4-G6-D1.*')
        assert digest(run)==gold,name
        assert (run/'local_dc.py').read_bytes()==((new if base==opt else old)/'local_dc.py').read_bytes()
        assert ('as_strided' in (run/'local_dc.py').read_text())==(base==ref)
        assert (run/'local_test.py').read_bytes()==((new if base==opt else old)/'local_test.py').read_bytes()
        print('CROSS_EXACT',name,flush=True)
        runs.append({i:json.loads((run/f'd3_s{i}.json').read_text()) for i in range(3,32)})
    analyze(runs)
    print('G7_C4G3_ABBA_COMPLETE')

if __name__=='__main__':
    if not __debug__: raise RuntimeError('Enable assertions')
    main()
