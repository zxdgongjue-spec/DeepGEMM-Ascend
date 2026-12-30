"""Replay D7D OPT under D6B profiling. Measure remaining inter-GMM work."""
import csv,hashlib,os,shutil,sys
from pathlib import Path
from statistics import mean
from collections import Counter
import d6b,d6c,d7d

def audit(root):
    patterns=Counter()
    spans=[]
    for seq in (4,5,9,16,26):
        block=[]
        for rank in range(8):
            p,=(root/f'run/trace_s{seq}_r{rank}').rglob('kernel_details.csv')
            g,t=d6c.kernels(p)
            for i in range(1,9):
                a,b=g[2*i][1],g[2*i+1][0]
                v,k,_=d6c.window(t,[],a,b)
                pat=' '.join(d6c.classify(name) for _,_,name in k)
                patterns[pat]+=1
                block.append((b-a,v['AG'],v['uncovered'],g[2*i+1][1]-b))
        spans.extend(block)
        print('D7E_US',seq,'MID AG UNCOVERED G2',*[round(mean(z),3) for z in zip(*block)])
    print('D7E_ORDER',dict(patterns))
    print('D7E_MEAN MID AG UNCOVERED G2',*[round(mean(z),3) for z in zip(*spans)])
    assert patterns=={'AIV AG':320},'inspect unexpected MID kernels'
    print('G7_D7E_MID_PASS 320')

def main(a,b,d,model):
    root=Path.cwd()
    assert (d/'exit_code.txt').read_text().strip()=='0'
    assert 'G7_D7D_COMPLETE' in (d/'controller.log').read_text().splitlines()
    opt=d/'OPT/run'
    h=(opt/d7d.H).read_bytes()
    assert hashlib.sha256(h).hexdigest()=='176cea3ae8d20ba1a28c9a226baa015b5ee5ec1ec60058e812eb85167328143b'
    dc=d7d.patch((a/'tp8/dualcol.py').read_text())
    assert dc==(opt/'dualcol.py').read_text()
    ref=root/'baseline'
    ref.mkdir()
    shutil.copy2(d/'OPT/routes.csv',ref)
    shutil.copy2(d/'controller.log',ref)
    os.environ['D6_D5']=str(ref)
    original=d6b.stage
    def stage(s):
        assert d7d.d5.stage(s)==(opt/'d5_rank.py').read_text()
        d7d.H.write_bytes(h)
        Path('dualcol.py').write_text(dc)
        return original(s)
    d6b.stage=stage
    d6b.main(a,b,model)
    os.chdir(root)
    audit(root)

if __name__=='__main__':
    if not __debug__: raise RuntimeError('enable assertions')
    main(*(Path(x).resolve() for x in sys.argv[1:]))
