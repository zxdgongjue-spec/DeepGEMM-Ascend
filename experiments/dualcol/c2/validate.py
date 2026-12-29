"""Single-card TP8 input packing with FP32 route weights and prefix metadata."""
import json, os, statistics
from pathlib import Path
import torch
import torch_npu
import g6_c2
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
g6_c2.prepare(str(root),Path('c1.asc').read_text(),Path('dispatch.asc').read_text())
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
    prefix=[sum(ms[:g]) for g in range(len(ms))]
    codes=[r | (prefix[r//256]<<16) for r in rows]
    assert n<=65536 and max(codes)<2**31
    encoded=torch.tensor(codes,device='npu',dtype=torch.int32)
    slots=torch.tensor([64*(r//256)+r%256 for r in valid],device='npu',dtype=torch.long)
    sort_idx=order.to('npu')
    meta=torch.tensor([[off,0x43524631] for off in prefix],dtype=torch.int32)
    meta_dev=meta.to('npu')
    rw=torch.zeros((len(ms),64),device='npu',dtype=torch.float32)
    probs=torch.empty((64,8),device='npu',dtype=torch.float32)
    pa,pb=[torch.randn(64,8).softmax(-1) for _ in range(2)]
    y=torch.empty((len(ms),256,512),device='npu',dtype=torch.bfloat16)
    initial=torch.full(y.shape,-93,dtype=torch.bfloat16)
    initial[:,128,:128]=0
    idx=torch.tensor(rows,device='npu',dtype=torch.int32)
    x=torch.empty((64,3264),dtype=torch.uint8,device='npu')
    a,b=[torch.randint(0,256,x.shape,dtype=torch.uint8) for _ in range(2)]
    # Same output buffers for both variants. Poison the full padded extent.
    guards=[torch.empty((n+2,w),device='npu',dtype=torch.int8) for w in (3072,192)]
    q,s=[z[1:-1] for z in guards]
    def ref():
        g6_c2._run(torch.npu.current_stream().npu_stream,x.data_ptr(),
                   idx.data_ptr(),q.data_ptr(),s.data_ptr(),0,0,n)
        sorted_p=probs.reshape(-1).index_select(0,sort_idx).float().contiguous()
        rw.view(-1).index_copy_(0,slots,sorted_p)
        y[:,128,:128].copy_(rw.view(torch.bfloat16))
        y[:,130,:4].copy_(meta_dev.view(torch.bfloat16))
    def native():
        g6_c2._run(torch.npu.current_stream().npu_stream,x.data_ptr(),
                   encoded.data_ptr(),q.data_ptr(),s.data_ptr(),probs.data_ptr(),y.data_ptr(),n)
    def verify(fn,label):
        for step,src in enumerate((a,b,a)):
            p=pb if step==1 else pa
            probs.copy_(p)
            y.copy_(initial)
            x.copy_(src)
            for z in guards:
                z.fill_(-93)
            sync()
            fn()
            sync()
            gold=initial.clone().view(torch.int32)
            gold[:,130,:2]=meta
            values=p.flatten()[order].view(torch.int32)
            for g,(off,m) in enumerate(zip(prefix,ms)):
                gold[g,128,:m]=values[off:off+m]
            actual=y.cpu().view(torch.int32)
            if not torch.equal(actual,gold):
                raise RuntimeError(('MISMATCH',seq,label,step,'workspace',(actual!=gold).sum().item()))
            for name,z,part in zip(('Q','SF'),guards,(src[:,:3072],src[:,3072:])):
                expected=torch.full(z.shape,-93,dtype=torch.int8)
                expected[torch.tensor(rows)+1]=part.contiguous().view(torch.int8).repeat_interleave(8,dim=0)
                got=z.cpu()
                if not torch.equal(got,expected):
                    raise RuntimeError(('MISMATCH',seq,label,step,name,(got!=expected).sum().item()))
    verify(ref,'ref_eager')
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
            print('C2_US',seq,'COPIES',copies,'REF',round(u,3),'NATIVE',round(v,3),'SAVE',round(u-v,3))
    print('C2_EXACT',seq)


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
print('G6_C2_EXACT_PASS')
