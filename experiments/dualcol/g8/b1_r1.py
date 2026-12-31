"""Stage B1 Direct SEQ 3 only. No changes to device kernels."""
import sys,shutil
from pathlib import Path
src=Path(sys.argv[1]).resolve()/'DIRECT/run'
dst=Path('run')
assert not dst.exists()
def skip(path,names):
    if Path(path)==src:
        return [n for n in names if n in ('jit','tmp','cache','__pycache__') or n.startswith(('passed_rank','epochs')) or n.endswith(('.log','.jsonl'))]
    return []
shutil.copytree(src,dst,ignore=skip)
for d in ['tmp','cache']+[f'jit/{i}' for i in range(8)]:
    (dst/d).mkdir(parents=True)
trace="""
def mark(tag):
    import time
    with open('stage'+os.environ['LOCAL_RANK']+'.log','a') as f:
        print(time.time_ns(),os.getpid(),tag,file=f,flush=True)
"""
h=dst/'b1_input.py'
s=h.read_text()
out=[]
for line in s.splitlines():
    t=line.strip()
    if t.startswith(('spec.loader.exec_module(','ext.prepare(','name=dist.group','h=_C.SymmBuffer','ptrs=list','h.buffer.zero_','table=torch.tensor','torch.npu.synchronize()','dist.barrier()')):
        pad=line[:len(line)-len(line.lstrip())]
        out.extend([pad+'mark('+repr('BEGIN '+t[:38])+')',line,pad+'mark('+repr('END '+t[:38])+')'])
    else: out.append(line)
h.write_text('\n'.join(out)+'\n'+trace)
p=dst/'d5_rank.py'
s=p.read_text()
def sub(a,b):
    global s
    assert s.count(a)==1,a
    s=s.replace(a,b)
sub('    log("D5_CASE",seq)','    if seq!=3: return\n    log("D5_CASE",seq)')
sub('    b1_input.setup(d.input_recv)',"""    b1_input.mark('SETUP_BEGIN')
    b1_input.setup(d.input_recv)
    b1_input.mark('SETUP_END')""")
sub("        fn=ep if", "        b1_input.mark('WARM '+name)\n        fn=ep if")
sub('        graph = torch.npu.NPUGraph()',"""        b1_input.mark('CAPTURE '+name)
        graph = torch.npu.NPUGraph()""")
sub('        graphs[name] = graph',"        b1_input.mark('CAPTURE_DONE '+name)\n        graphs[name] = graph")
for expr in ("graphs['ep'].replay()","graphs[arm].replay()"):
    line=next(l for l in s.splitlines() if l.strip()==expr)
    sub(line,line[:len(line)-len(line.lstrip())]+"b1_input.mark('REPLAY '+str(step)+' '+"+("'ep'" if "'ep'" in expr else "str(arm)")+")\n"+line)
a=s.index('    events = {n: [] for n in graphs}')
b=s.index('def load_ep():',a)
s=s[:a]+"""    fence()
    b1_input.mark('EXACT_DONE')
    buf=b1_input.h.buffer.cpu()
    v=buf[561152:563200].view(torch.int32)[::8].tolist()
    assert len(set(v))==1 and 9<=v[0]<65535,v
    b1_input.mark('EPOCH '+str(v[0]))
    fence()
    b1_input.table=None
    b1_input.h=None
    fence()
    b1_input.mark('RELEASE_DONE')

"""+s[b:]
p.write_text(s)
for f in (p,h): compile(f.read_text(),str(f),'exec')
for f in ['input.asc','dualcol.py','combine.asc']:
    assert (dst/f).read_bytes()==(src/f).read_bytes()
print('B1_R1_STAGE_PASS')
