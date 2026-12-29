import os, json, gc
from pathlib import Path
import torch, torch_npu
torch.npu.set_device(0)
import local_dc as m
from deep_gemm import _C
import g6_c2,g6_native
pkg=Path('N/deep_gemm').resolve()
assert Path(_C.__file__).resolve().parent==pkg
assert _C.mega_moe_compiled_aic()==32
_C.set_num_sms(32)
sync=torch.npu.synchronize
g6_c2.prepare(str(pkg),Path('c1.asc').read_text(),Path('dispatch.asc').read_text())
g6_native.prepare(str(pkg),Path('combine.asc').read_text())
print('LOCAL_JIT_READY')
dev='npu:0'
weights=[]
for rank in range(8):
    m.logical_rank=rank
    weights.append(m.load_dc_weights(os.environ['MODEL'],rank,8,dev))
    sync()
    print('WEIGHT_READY',rank)
plans={p['seq']:p for p in json.loads(Path('routes.json').read_text())}

@torch.no_grad()
def case(seq):
    ds=[]
    for rank,w in enumerate(weights):
        m.logical_rank=rank
        d=m.DualCol(plans[seq],w,dev)
        d.w1,d.w2=m.pack(d.w1,True),m.pack(d.w2,False)
        d.tiled=d.use_vf=d.c3f_enabled=d.g3_byte=True
        ds.append(d)
    p=torch.empty((64,8),dtype=torch.float32,device=dev)
    def feed(k):
        gen=torch.Generator().manual_seed(42000+seq*10+k)
        x=torch.randn(64,6144,generator=gen,dtype=torch.bfloat16)
        p.copy_(torch.rand(64,8,generator=gen).softmax(1))
        chunks=[torch.cat(m.quant(v.contiguous().to(dev)),1) for v in x.chunk(8)]
        packed=torch.cat(chunks,0)
        assert packed.shape==(64,3264) and packed.dtype==torch.uint8
        for d in ds:
            d.input_recv.copy_(packed)
        sync()
    def body(arm):
        mid=torch.cat([d.first(p,arm) for d in ds],0)
        for d in ds:
            d.g5_mid_recv.copy_(mid)
        return torch.cat([d.second(arm) for d in ds],1)
    def reset():
        for d in ds:
            d.a1.zero_()
            d.s1.fill_(0x7f7f)
            d.y1.zero_()
            d.g5_mid_recv.zero_()
            d.s2.fill_(0x7f7f)
            d.y2.fill_(float('nan'))
            d.sent.fill_(float('nan'))
        sync()
    def snapshot(y):
        sync()
        z=y.cpu()
        assert z.shape==(64,6144) and torch.isfinite(z).all() and z.abs().max()>0
        return [z.view(torch.int16)]+[d.compact.cpu() for d in ds]+[
            d.y2.index_select(0,d.valid).cpu().view(torch.int16) for d in ds]
    stream=torch.npu.Stream()
    graphs={}
    feed(0)
    for arm in ('ref','opt1','opt2'):
        reset()
        with torch.npu.stream(stream):
            for _ in range(3):
                body(arm)
        sync()
        graph=torch.npu.NPUGraph()
        with torch.npu.graph(graph,stream=stream):
            result=body(arm)
        sync()
        graphs[arm]=(graph,result)
    for step,k in enumerate((0,1,0)):
        feed(k)
        reset()
        gold=snapshot(body('ref'))
        if step==0:
            first=gold[0]
        else:
            assert torch.equal(first,gold[0])==(step==2)
        for arm,(graph,result) in graphs.items():
            reset()
            result.fill_(float('nan'))
            sync()
            graph.replay()
            got=snapshot(result)
            for j,(a,b) in enumerate(zip(gold,got)):
                if not torch.equal(a,b):
                    raise RuntimeError(('MISMATCH',seq,step,arm,j,(a!=b).sum().item()))
            print('LOCAL_EXACT',seq,step,arm)
    sync()
    if os.getenv("D3_PERF")=="1":
        from local_perf import measure
        measure(seq,ds[0],p,gold)

for seq in (sorted(plans) if os.getenv('D1_ALL')=='1' else [16,9,5]):
    print('CASE_BEGIN',seq)
    case(seq)
    gc.collect()
    sync()
    torch.npu.empty_cache()
print('D1_LOCAL_PASS')
