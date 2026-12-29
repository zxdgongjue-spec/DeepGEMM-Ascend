"""Standalone G6-B2 synthetic TP8-shard test. Use one reserved NPU."""
import json
import os
import statistics
from pathlib import Path
import torch
import torch_npu
import g6_native
from g6_combine import compose_rows, restore

if not __debug__:
    raise RuntimeError('enable assertions')
copies=int(os.environ.get('G6_COPIES','1'))
assert copies in (1,4,16)
print('COPIES_PER_GRAPH',copies)
torch.npu.set_device(0)
assert torch.npu.mem_get_info()[0] > 4 * 1024**3, "STOP_LOW_FREE_HBM"
torch.manual_seed(616)
sync = torch.npu.synchronize
root = Path(os.environ['DG_NATIVE_FP4_ROOT'])/'deep_gemm'
print('JIT_BEGIN',root)
g6_native.prepare(str(root), Path('combine.asc').read_text())
print('JIT_READY')
stream = torch.npu.Stream()


def test(p):
    seq = p['seq']
    ids = torch.tensor(p['original_ids'], dtype=torch.long).flatten()
    order = ids.argsort(stable=True)
    inv = order.argsort()
    counts = torch.bincount(ids, minlength=256)
    counts = counts[counts > 0].tolist()
    valid = [256*g+j for g,m in enumerate(counts) for j in range(m)]
    n = 256*len(counts)
    rows = compose_rows(valid, inv.tolist())
    assert len(rows) == 512 and sorted(rows) == valid and max(rows) < n
    v, i, j = [torch.tensor(x, device='npu', dtype=torch.long)
               for x in (valid, inv.tolist(), rows)]
    idx = j.int().contiguous()
    y = torch.full((n,768),float('nan'),dtype=torch.bfloat16,device='npu')
    guard = torch.full((66,768),-37,dtype=y.dtype,device='npu')
    out = guard[1:-1]
    a,b = [torch.randn(512,768).bfloat16().to('npu') for _ in range(2)]
    def ref(k):
        return restore(y,v,i,k).reshape(64,8,768).float().sum(1).bfloat16()
    def native():
        g6_native._run(torch.npu.current_stream().npu_stream, y.data_ptr(),
                       idx.data_ptr(),out.data_ptr(),n)
        return out
    y.index_copy_(0,v,a)
    sync()
    graphs,outputs = [],[]
    for fn in (lambda:ref(None),lambda:ref(j),native):
        with torch.npu.stream(stream):
            for _ in range(4):
                fn()
            sync()
            g = torch.npu.NPUGraph()
            with torch.npu.graph(g,stream=stream):
                for _ in range(copies):
                    result = fn()
            graphs.append(g)
            outputs.append(result)
        sync()
    for step,data in enumerate((a,b,a)):
        y.index_copy_(0,v,data)
        expected = ref(None).cpu()
        assert torch.isfinite(expected).all()
        if step == 0:
            first = expected
        else:
            assert torch.equal(first,expected) == (step == 2)
        out.fill_(float('nan'))
        eager = native().cpu()
        for dst in outputs:
            dst.fill_(float('nan'))
        sync()
        for g in graphs:
            g.replay()
        sync()
        assert (guard[0].cpu()==-37).all() and (guard[-1].cpu()==-37).all()
        for label,z in zip(('eager','ref','single','native'),[eager]+outputs):
            got=z.cpu()
            diff=(got.view(torch.int16)!=expected.view(torch.int16)).sum().item()
            if diff:
                x=data.cpu()[inv].reshape(64,8,768).float()
                serial=torch.zeros(64,768)
                for k in range(8):
                    serial.add_(x[:,k])
                sd=(got.view(torch.int16)!=serial.bfloat16().view(torch.int16)).sum().item()
                raise RuntimeError(('MISMATCH',seq,step,label,diff,'SERIAL_DIFF',sd))
    print('B2_EXACT',seq)
    if seq in (5,9,16,19,24,27):
        times=[[] for _ in graphs]
        for r in range(36):
            for m in ((0,1,2) if r%2==0 else (2,1,0)):
                start,end=[torch.npu.Event(enable_timing=True) for _ in range(2)]
                sync()
                start.record()
                for _ in range(50):
                    graphs[m].replay()
                end.record()
                sync()
                if r>=6:
                    times[m].append(start.elapsed_time(end)*1000/(50*copies))
        Path(f's{seq}.json').write_text(json.dumps(times))
        print('B2_US REF SINGLE NATIVE',seq,*[round(statistics.median(t),3) for t in times])


plans=json.loads(Path('routes.json').read_text())
assert sorted(p['seq'] for p in plans)==list(range(3,32))
with torch.no_grad():
    for p in plans:
        test(p)
print('G6_B2_EXACT_PASS')
