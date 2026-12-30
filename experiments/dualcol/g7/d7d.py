"""D7D same-device TP8 sequential A/B using frozen D5 and D7C kernels."""
import csv,hashlib,os,sys,statistics as st,shutil
from pathlib import Path
import d5

H=Path('N/deep_gemm/include/deep_gemm/fp8_gemm.hpp')
def patch(s):
    i=s.index('            mid=recv_mid.view(')
    j=s.index('        self.grouped(',i)
    assert 'self.s2' in s[i:j] and 'full_s' in s[i:j]
    assert 'self.a2,self.s2' in s[j:j+100]
    t=s[:i]+"""            assert recv_mid.data_ptr()==self.a2.data_ptr()
            assert self.g5_prefix.data_ptr()==self.a2.data_ptr()+557056
        else:
            raise RuntimeError("D7D requires tiled TP8 compact input")

"""+s[j:]
    assert t.count('dist.all_gather_into_tensor(')==2 and t.count('dist.all_to_all_single(')==1
    assert 'full_s' not in t
    compile(t,'dualcol.py','exec')
    return t

def main(base,d4,c,model):
    assert (c/'exit_code.txt').read_text().strip()=='0'
    assert 'G7_D7C_ABBA_COMPLETE' in (c/'controller.log').read_text().splitlines()
    root=Path.cwd()
    data=[]
    original=d5.stage
    for arm,digest in [('REF','4cf35a45f604e8cdec1922adfcfa3c88436cafdb6b70436dd78ef713b7bfb514'),
                       ('OPT','176cea3ae8d20ba1a28c9a226baa015b5ee5ec1ec60058e812eb85167328143b')]:
        h=(c/(arm+'_A')/'probe'/H).read_bytes()
        assert hashlib.sha256(h).hexdigest()==digest and h==(c/(arm+'_B')/'probe'/H).read_bytes()
        def stage(s):
            assert Path(H).read_bytes()==(base/'tp8'/H).read_bytes()
            if arm=='OPT':
                Path(H).write_bytes(h)
                p=Path('dualcol.py')
                p.write_text(patch(p.read_text()))
            else:
                assert Path(H).read_bytes()==h
            return original(s)
        d5.stage=stage
        print('BEGIN',arm,flush=True)
        (root/arm).mkdir()
        os.chdir(root/arm)
        d5.main(base,d4,model)
        os.chdir(root)
        with open(root/arm/'routes.csv') as f:
            data.append({(x['metric'],int(x['seq'])):x for x in csv.DictReader(f)})
        print('D7D_ARM_PASS',arm,flush=True)
    rows=[]
    for m in ('event','wall'):
        part=[]
        for i in range(3,32):
            a,b=data
            x,y=[float(t[m,i]['opt2']) for t in data]
            e,f=[float(t[m,i]['ep']) for t in data]
            part.append(dict(metric=m,seq=i,ref=x,opt=y,ep_ref=e,ep_opt=f,save=x-y,ep_shift=f-e,gap=y-f,gap_drop=x-e-y+f))
        rows.extend(part)
        print('D7D_US',m,*[f'{k}={st.mean(t[k] for t in part):.3f}' for k in list(part[0])[2:]],
              'WIN_REF',sum(t['save']>0 for t in part),'WIN_EP',sum(t['gap']<0 for t in part),'/29')
    with open('comparison.csv','x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    print('G7_D7D_COMPLETE')

if __name__=='__main__':
    if not __debug__: raise RuntimeError('enable assertions')
    main(*(Path(x).resolve() for x in sys.argv[1:]))
