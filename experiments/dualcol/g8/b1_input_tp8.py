"""B1: live TP8 input transport only. Run from a fresh results directory."""
import ast,os,sys,shutil,csv,statistics as st
from pathlib import Path
import d5
root=Path.cwd()
run=Path(sys.argv[1]).resolve()/'OPT/run'
base,d4,model=map(lambda x:Path(x).resolve(),sys.argv[2:])
code=next(ast.literal_eval(n.value) for n in ast.parse(Path('a4d3.py').read_text()).body
          if isinstance(n,ast.Assign) and getattr(n.targets[0],'id','')=='CODE')
assert code.count('auto snap=')==1 and code.count('src+=prev*width;')==1
code=code.replace('prev>=32u','prev>=65535u').replace('auto snap=src+32u*width+prev*64u*b;',
    'auto snap=reinterpret_cast<__gm__ uint8_t*>(asc_load_dev(table+8));').replace('src+=prev*width;','')
assert 'prev>=65535u' in code and 'prev*width' not in code
helper="""
import torch,os,importlib.util
import torch.distributed as dist
from pathlib import Path
h=None
table=None
def setup(y):
    global h,table,ext,r,dest
    from deep_gemm import _C
    import g6_native
    r=dist.get_rank()
    assert dist.get_world_size()==8 and y.is_contiguous() and y.numel()*y.element_size()==208896
    if h is None:
        p=next(Path('private').glob('g6_native*.so')).resolve()
        spec=importlib.util.spec_from_file_location('private.g6_native',p)
        ext=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ext)
        assert ext is not g6_native and Path(ext.__file__).resolve()==p
        ext.prepare(str(Path('N/deep_gemm').resolve()),Path('input.asc').read_text())
        name=dist.group.WORLD._get_backend(torch.device('npu')).get_hccl_comm_name(r)
        h=_C.SymmBuffer(r,8,name,1376256)
    ptrs=list(h.buffer_ptrs)
    assert len(set(ptrs))==8 and ptrs[r]==h.buffer.data_ptr()
    assert h.buffer.numel()==1376256 and h.buffer.element_size()==1
    h.buffer.zero_()
    dest=y.data_ptr()
    table=torch.tensor(ptrs+[y.data_ptr()],device='npu',dtype=torch.int64)
    torch.npu.synchronize()
    dist.barrier()
    torch.npu.synchronize()
def send(x,y):
    assert dest==y.data_ptr() and x.is_contiguous() and x.numel()*x.element_size()==26112
    ext._run(torch.npu.current_stream().npu_stream,x.data_ptr(),table.data_ptr(),h.buffer.data_ptr(),4*r+4)
def finish(seq):
    global h,table
    torch.npu.synchronize()
    dist.barrier()
    torch.npu.synchronize()
    a=h.buffer.cpu()
    v=a[561152:563200].view(torch.int32)[::8].tolist()
    e=v[0]
    assert len(set(v))==1 and 400<=e<65535,(r,seq,v)
    for slot in (0,1):
        k=slot*688128+557056
        assert a[k:k+4096].view(torch.int32)[::8].tolist()==[e-((e-1-slot)%2)]*128
    with open(f'epochs{r}.txt','a') as f: print(seq,e,file=f)
    table=None
    if seq==31:
        h=None
"""
def stage(_):
    s=(run/'d5_rank.py').read_text()
    dc=(run/'dualcol.py').read_text()
    header=Path('N/deep_gemm/include/deep_gemm/fp8_gemm.hpp')
    header.write_bytes((run/header).read_bytes())
    if arm=='DIRECT':
        import re
        pat=r'(?m)^([ ]*)dist\.all_gather_into_tensor\(\s*self\.input_recv\s*,\s*packed_x\s*,?\s*\)'
        dc,n=re.subn(pat,lambda m:m[1]+"if arm=='opt2' and getattr(self,'_b1',False):\n"+m[1]+"    import b1_input\n"+m[1]+"    b1_input.send(packed_x,self.input_recv)\n"+m[1]+"else:\n    "+m[0],dc)
        assert n==1,n
        assert s.count('    graphs={}')==1 and s.count("    with open(f'passed_rank")==1
        s=s.replace('    graphs={}',"    import b1_input\n    b1_input.setup(d.input_recv)\n    d._b1=True\n    graphs={}")
        s=s.replace("    with open(f'passed_rank","    b1_input.finish(seq)\n    with open(f'passed_rank")
        Path('private').mkdir()
        shutil.copy2(next(Path('.').glob('g6_native*.so')),'private')
        Path('input.asc').write_text(code)
        Path('b1_input.py').write_text(helper)
        compile(helper,'b1_input.py','exec')
    compile(dc,'dualcol.py','exec')
    compile(s,'d5_rank.py','exec')
    Path('dualcol.py').write_text(dc)
    return s
d5.stage=stage
import tempfile
with tempfile.TemporaryDirectory(dir=root) as tmp:
    os.chdir(tmp)
    arm='DIRECT'
    header=Path('N/deep_gemm/include/deep_gemm/fp8_gemm.hpp')
    header.parent.mkdir(parents=True)
    shutil.copy2(next(run.glob('g6_native*.so')),'.')
    stage(None)
    os.chdir(root)
print('B1_PATCH_PASS',flush=True)
data=[]
for arm in ('HCCL','DIRECT'):
    print('BEGIN',arm,flush=True)
    (root/arm).mkdir()
    os.chdir(root/arm)
    d5.main(base,d4,model)
    if arm=='DIRECT':
        epochs=[Path(f'epochs{i}.txt').read_text() for i in range(8)]
        assert len(set(epochs))==1 and [int(t.split()[0]) for t in epochs[0].splitlines()]==list(range(3,32))
    os.chdir(root)
    with open(root/arm/'routes.csv') as f:
        data.append({(x['metric'],int(x['seq'])):x for x in csv.DictReader(f)})
for m in ('event','wall'):
    a,b=data
    rows=[]
    for i in range(3,32):
        h,d,ep0,ep1=[float(t[m,i][k]) for k in ('opt2','ep') for t in data]
        rows.append((h,d,h-d,ep0,ep1,ep1-ep0,d-ep1))
    print('B1_US',m,'HCCL DIRECT SAVE EP_BASE EP_DIRECT EP_SHIFT GAP',*[round(st.mean(x),3) for x in zip(*rows)],'WIN',sum(x[2]>0 for x in rows),'/29')
print('G8_B1_COMPLETE')
