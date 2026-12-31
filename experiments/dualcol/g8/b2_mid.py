"""G8 B2: compare frozen B1 against Input + Mid push. Fresh cwd only."""
import os,sys,re,shutil,csv,statistics as st
from pathlib import Path
import d5,wait_b1w2
root=Path.cwd()
r3,base,d4,model=[Path(x).resolve() for x in sys.argv[1:]]
src=r3/'DIRECT/run'
header=Path('N/deep_gemm/include/deep_gemm/fp8_gemm.hpp')
def one(s,a,b):
    assert s.count(a)==1,a
    return s.replace(a,b)
def patch(dc,s,h):
    pat=r'(?m)^( +)dist\.all_gather_into_tensor\(\s*recv_mid\s*,\s*send\s*,?\s*\)'
    def repl(m):
        pad=m[1]
        return pad+("if arm=='opt2' and getattr(self,'_b1',False):\n"+pad+
                    "    import b1_input\n"+pad+"    b1_input.mid(send,recv_mid)\n"+pad+"else:\n    "+m[0])
    dc,n=re.subn(pat,repl,dc)
    assert n==1,n
    s=one(s,'b1_input.setup(d.input_recv)','b1_input.setup(d.input_recv,d.g5_mid_recv)')
    h=one(h,'def setup(y):',"""def setup(y,z):
    global mt,md
    assert z.is_contiguous() and z.numel()*z.element_size()==557056""")
    h=one(h,'    dest=y.data_ptr()',"""    dest=y.data_ptr()
    md=z.data_ptr()
    mt=torch.tensor(ptrs+[md],device='npu',dtype=torch.int64)""")
    h+="""
def mid(x,y):
    assert y.data_ptr()==md and x.is_contiguous() and x.numel()*x.element_size()==69632
    ext._run(torch.npu.current_stream().npu_stream,x.data_ptr(),mt.data_ptr(),h.buffer.data_ptr(),4*r+5)
"""
    return dc,s,h
original=tuple((src/f).read_text() for f in ['dualcol.py','d5_rank.py','b1_input.py'])
variant=patch(*original)
for t in variant: compile(t,'B2','exec')
kernel=(src/'input.asc').read_text()
for token in ('mode=config%4u','8704u','table+8','prev%2u','peer+512'):
    assert token in kernel,token
print('B2_STATIC_PASS',flush=True)
def stage(_):
    dc,s,h=original if arm=='B1' else variant
    Path('private').mkdir()
    lib,=Path('.').glob('g6_native*.so')
    assert lib.read_bytes()==(src/lib).read_bytes()
    shutil.copy2(lib,'private')
    shutil.copyfile(src/header,header)
    Path('dualcol.py').write_text(dc)
    Path('b1_input.py').write_text(h)
    Path('input.asc').write_text(kernel)
    return s
d5.stage=stage
d5.ready=lambda _:wait_b1w2.inspect(0)
data=[]
for arm,count in [('B1',409),('B2',818)]:
    print('BEGIN',arm,flush=True)
    (root/arm).mkdir()
    os.chdir(root/arm)
    d5.main(base,d4,model)
    for i in range(8):
        assert [tuple(map(int,l.split())) for l in Path(f'epochs{i}.txt').read_text().splitlines()]==[(j,count) for j in range(3,32)],i
    print('B2_ARM_PASS',arm,count,flush=True)
    os.chdir(root)
    with open(root/arm/'routes.csv') as f:
        data.append({(v['metric'],int(v['seq'])):(float(v['opt2']),float(v['ep'])) for v in csv.DictReader(f)})
with open('comparison.csv','x') as f:
    w=csv.writer(f)
    names='B1 B2 SAVE EP1 EP2 GAP_DROP GAP NEED_1_10'.split()
    w.writerow(['metric','seq',*names])
    for m in ('event','wall'):
        rows=[]
        for j in range(3,32):
            (a,e),(b,g)=[d[m,j] for d in data]
            row=[a,b,a-b,e,g,a-e-b+g,b-g,b-g/1.1]
            rows.append(row)
            w.writerow([m,j,*row])
        print('B2_US',m,*[f'{k}={st.mean(v):.3f}' for k,v in zip(names,zip(*rows))],
              'WIN_B1',sum(t[2]>0 for t in rows),'WIN_EP',sum(t[6]<0 for t in rows),'/29')
print('G8_B2_COMPLETE')
