"""Single-card TP8 input packing only, after AllGather and before route weights."""
import json, os, statistics
from pathlib import Path
import torch
import torch_npu
import g6_dispatch
from g6_combine import compose_rows

if not __debug__:
    raise RuntimeError('Assertions required')
torch.npu.set_device(0)
assert torch.npu.mem_get_info()[0] > 4*1024**3
torch.manual_seed(616)
sync=torch.npu.synchronize
stream=torch.npu.Stream()
root=Path(os.environ['DG_NATIVE_FP4_ROOT'])/'deep_gemm'
print('JIT_BEGIN',root)
g6_dispatch.prepare(str(root),Path('dispatch.asc').read_text())
print('JIT_READY')
results={1:[],16:[]}


def test(plan):
    seq=plan['seq']
    ids=torch.tensor(plan['original_ids']).flatten()
    order=ids.argsort(stable=True)
    counts=torch.bincount(ids)
    ms=counts[counts>0].tolist()
    n=len(ms)*256
    valid=[256*g+r for g,m in enumerate(ms) for r in range(m)]
    rows=compose_rows(valid,order.argsort().tolist())
    assert len(set(rows))==512 and sorted(rows)==valid and max(ms)<=64
    dst=torch.tensor(valid,device='npu',dtype=torch.long)
    idx=torch.tensor(rows,device='npu',dtype=torch.int32)
    tokens=(order//8).to('npu')
    x=torch.empty((64,3264),dtype=torch.uint8,device='npu')
    a,b=[torch.randint(0,256,x.shape,dtype=torch.uint8) for _ in range(2)]
    # Same output buffers for both variants. Poison the full padded extent.
    guards=[torch.empty((n+2,w),device='npu',dtype=torch.int8) for w in (3072,192)]
    q,s=[z[1:-1] for z in guards]
    def ref():
        routed=x.index_select(0,tokens)
        aq=routed[:,:3072].contiguous().view(torch.int8)
        sf=routed[:,3072:].contiguous().view(torch.int16)
        q.index_copy_(0,dst,aq)
        s.index_copy_(0,dst,sf.view(torch.int8))
    def native():
        g6_dispatch._run(torch.npu.current_stream().npu_stream,x.data_ptr(),
                         idx.data_ptr(),q.data_ptr(),s.data_ptr(),n)
    def verify(fn,label):
        for step,src in enumerate((a,b,a)):
            x.copy_(src)
            for z in guards:
                z.fill_(-93)
            sync()
            fn()
            sync()
            for name,z,part in zip(('Q','SF'),guards,(src[:,:3072],src[:,3072:])):
                expected=torch.full(z.shape,-93,dtype=torch.int8)
                expected[torch.tensor(rows)+1]=part.contiguous().view(torch.int8).repeat_interleave(8,dim=0)
                got=z.cpu()
                if not torch.equal(got,expected):
                    raise RuntimeError(('MISMATCH',seq,label,step,name,(got!=expected).sum().item()))
    verify(native,'eager')
    timed=seq in (5,9,16,19,24,27)
    for copies in ((1,16) if timed else (1,)):
        graphs=[]
        for fn in (ref,native):
            with torch.npu.stream(stream):
                for _ in range(4):
                    fn()
                sync()
                graph=torch.npu.NPUGraph()
                with torch.npu.graph(graph,stream=stream):
                    for _ in range(copies):
                        fn()
                graphs.append(graph)
            sync()
            verify(graph.replay,(fn.__name__,copies))
        if timed:
            samples=[[],[]]
            for r in range(36):
                for m in ((0,1) if r%2==0 else (1,0)):
                    start,end=[torch.npu.Event(enable_timing=True) for _ in range(2)]
                    sync()
                    start.record()
                    for _ in range(50):
                        graphs[m].replay()
                    end.record()
                    sync()
                    if r>=6:
                        samples[m].append(start.elapsed_time(end)*1000/(50*copies))
            Path(f's{seq}_x{copies}.json').write_text(json.dumps(samples))
            u,v=map(statistics.median,samples)
            results[copies].append((u,v))
            print('C1_US',seq,'COPIES',copies,'REF',round(u,3),'NATIVE',round(v,3),'SAVE',round(u-v,3))
    print('C1_EXACT',seq)


plans=json.loads(Path('routes.json').read_text())
assert sorted(p['seq'] for p in plans)==list(range(3,32))
torch.set_num_threads(4)
with torch.no_grad():
    for plan in plans:
        test(plan)
for copies,rows in results.items():
    assert len(rows)==6
    u,v=map(statistics.mean,zip(*rows))
    print('SUMMARY',copies,'REF',round(u,3),'NATIVE',round(v,3),'SAVE',round(u-v,3),
          'WIN',sum(x>y for x,y in rows),'/6')
print('G6_C1_EXACT_PASS')
