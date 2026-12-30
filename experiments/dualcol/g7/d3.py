"""G7 D3: single NPU, cooperative execution of eight D12 forwards. No HCCL."""
from pathlib import Path
import ast,os,re,shutil,subprocess,sys,time,textwrap

body="""
    def body(arm):
        tasks=[d.forward(inputs[i],p,arm) for i,d in enumerate(ds)]
        for step,(tag,shape,dtype) in enumerate([
            ('ag',(8,3264),torch.uint8),('ag',(512,136),torch.uint8),
            ('a2a',(64,768),torch.bfloat16)]):
            batch=[next(t) for t in tasks]
            for name,recv,send in batch:
                assert name==tag and send.shape==shape and send.dtype==dtype
                assert recv.dtype==dtype and recv.is_contiguous() and send.is_contiguous()
            sends=[v[2] for v in batch]
            for dst,(_,recv,_) in enumerate(batch):
                if tag=='ag':
                    assert recv.shape==(8*shape[0],shape[1])
                    for src,x in enumerate(sends):
                        recv.narrow(0,src*shape[0],shape[0]).copy_(x)
                else:
                    assert recv.shape==shape
                    for src,x in enumerate(sends):
                        recv.narrow(0,src*8,8).copy_(x.narrow(0,dst*8,8))
        result=[]
        for t in tasks:
            try:
                next(t)
            except StopIteration as end:
                result.append(end.value)
            else:
                raise RuntimeError('extra collective')
        return torch.cat(result,0)
"""

def check_names(code,name):
    import builtins,symtable
    top=symtable.symtable(code,name,'exec')
    known=set(dir(builtins)) | {'__file__','__name__'} | {
        x.get_name() for x in top.get_symbols()
        if x.is_assigned() or x.is_imported() or x.is_namespace()}
    def visit(table):
        for x in table.get_symbols():
            if x.is_global() and x.is_referenced() and x.get_name() not in known:
                raise NameError(f"{name}: {table.get_name()} missing {x.get_name()}")
        for child in table.get_children():
            visit(child)
    visit(top)

def generate(root):
    bench=(root/'tp8/bench8.py').read_text()
    dc=(root/'tp8/dualcol.py').read_text()
    test=(root/'frozen/local_test.py').read_text()
    assert dc.count('dist.all_gather_into_tensor(')==3 and dc.count('dist.all_to_all_single(')==1
    dc=dc.replace('import torch.distributed as dist','logical_rank=0').replace('dist.get_rank()','logical_rank').replace('dist.get_world_size()','8')
    dc=dc.replace('dist.all_gather_into_tensor(',"yield ('ag',").replace('dist.all_to_all_single(',"yield ('a2a',")
    assert 'dist.' not in dc and 'dc_row_v1.run(' in dc
    pack,=[n for n in ast.parse(bench).body if isinstance(n,ast.FunctionDef) and n.name=='pack']
    dc+='\n'+ast.get_source_segment(bench,pack)+'\n'
    i=test.index('        d.w1,d.w2=m.pack')
    j=test.index('        ds.append(d)',i)
    init=bench[bench.index('    d.w1,d.w2=('):bench.index('    x=torch.empty(')]
    assert init.count('pack(d.w')==2 and 'm.pack(' not in init
    init=init.replace('pack(d.w','m.pack(d.w')
    assert 'import local_dc as m' in test
    init=init.replace("check(len(counts)","assert (len(counts)").replace(", f'PLAN_{seq}')",")")
    assert 'check(' not in init and 'sum(counts)==512' in init
    test=test[:i]+textwrap.indent(init,'    ')+test[j:]
    i=test.index('        for d in ds:',test.index('    def feed(k):'))
    j=test.index('    def reset():',i)
    test=test[:i]+"""        for dst,x in zip(inputs,chunks):
            dst.copy_(x)
        sync()
    inputs=[torch.empty((8,3264),dtype=torch.uint8,device=dev) for _ in ds]
"""+body+test[j:]
    test=test.replace("            d.a1.zero_()", """            d.input_recv.zero_()
            d.recv.fill_(float('nan'))
            d.output.fill_(float('nan'))
            d.a1.zero_()""")
    assert test.count("print('G7_DIGEST'")==1 and 'd.first(' not in test
    for name,code in [('local_dc.py',dc),('d3_test.py',test)]:
        compile(code,name,'exec')
        check_names(code,name)
        Path(name).write_text(code)
    print('D3_PACK_AND_NAMES_PASS')
    print('D3_GENERATION_PASS')

def main(root,model,dev):
    assert dev in list('01234567') and (model/'quant_model_weights.safetensors.index.json').is_file()
    assert (root/'exit_code.txt').read_text().strip()=='0'
    subprocess.run(['sha256sum','--quiet','-c','source.sha256'],cwd=root,check=True)
    gold=(root/'frozen/digests.txt').read_text().splitlines()
    assert len(gold)==87
    shutil.copytree(root/'tp8','run')
    os.chdir('run')
    generate(root)
    for name in ['jit','tmp','cache']: Path(name).mkdir()
    env=dict(os.environ,MODEL=str(model),ASCEND_RT_VISIBLE_DEVICES=dev,D1_ALL='1',D3_PERF='0',
        DG_NATIVE_FP4_ROOT=str(Path('N').resolve()),PYTHONPATH=str(Path('N').resolve())+os.pathsep+os.getenv('PYTHONPATH',''),
        DG_JIT_CACHE_DIR=str(Path('jit').resolve()),XDG_CACHE_HOME=str(Path('cache').resolve()),
        TMPDIR=str(Path('tmp').resolve()),OMP_NUM_THREADS='4',PYTHONDONTWRITEBYTECODE='1')
    stable=0
    for _ in range(360):
        raw=subprocess.check_output(['npu-smi','info'],text=True,timeout=30)
        lines=raw.splitlines()
        ready=False
        for j,line in enumerate(lines[:-1]):
            if re.search(fr'\|\s*{dev}\s*\|\s*Ascend950DT\s*\|\s*OK\s*\|',line):
                mem=re.findall(r'(\d+)\s*/\s*(\d+)',lines[j+1])
                ready=bool(mem and int(mem[-1][0])<10000 and re.search(fr'No running processes found in NPU\s+{dev}\b',raw))
        stable=stable+1 if ready else 0
        print('DEVICE',dev,'STABLE',stable,flush=True)
        if stable==2: break
        time.sleep(10)
    else: raise RuntimeError('STOP_NO_READY_DEVICE')
    with open('bench.log','w') as f:
        with subprocess.Popen([sys.executable,'-u','d3_test.py'],env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True) as proc:
            for line in proc.stdout:
                f.write(line)
                if not line.startswith(('LOCAL_EXACT','[RANK','G7_DIGEST')): print(line,end='',flush=True)
            assert proc.wait()==0,proc.returncode
    lines=Path('bench.log').read_text().splitlines()
    got=[x for x in lines if x.startswith('G7_DIGEST ')]
    assert len(got)==87 and 'D1_LOCAL_PASS' in lines
    for x,y in zip(gold,got): assert x==y,('DIGEST_MISMATCH',x,y)
    assert sum(x.startswith('LOCAL_EXACT ') for x in lines)==261
    print('G7_D3_SIM_PASS 87 DIGESTS 261 GRAPH_CHECKS')

if __name__=='__main__':
    if not __debug__: raise RuntimeError('Assertions required')
    main(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve(),sys.argv[3])
