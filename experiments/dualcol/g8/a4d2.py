"""D2: 32 operations per sample, depth operations per captured graph.
Eight-rank fixed payload transport probe. ACK means READY observed, no downstream consumer."""
import os,time,json,statistics as st,math
from pathlib import Path
r=int(os.environ['LOCAL_RANK'])
os.environ['DG_JIT_CACHE_DIR']=str(Path('jit',str(r)).resolve())
import torch,torch_npu
import torch.distributed as dist
from a4b import fence
CODE=r"""
#include <deep_gemm/mega_moe_topology.hpp>
#include <deep_gemm/ascend.hpp>
#include <deep_gemm/layout/mega_moe.hpp>
#include <deep_gemm/simd/mega_moe.hpp>
#include <c_api/cache_ctrl/cache_ctrl.h>
namespace deep_gemm {
__global__ __vector__ void g6_combine(__gm__ uint8_t* src, __gm__ uint64_t* table,
                                     __gm__ uint8_t* base, uint32_t config) {
    asc_init();
    const uint32_t i=asc_get_block_idx();
    if(i>=64) return;
    const uint32_t rank=config/4u-1u, mode=config%4u, p=i/8u, j=i%8u;
    const uint32_t b=mode==0?3264u:(mode==1?8704u:1536u);
    const uint32_t dest=rank*8u+j;
    auto remote=reinterpret_cast<__gm__ uint8_t*>(asc_load_dev(table+p));
    auto flags=reinterpret_cast<__gm__ uint32_t*>(base+557056u+i*32u);
    auto peer=reinterpret_cast<__gm__ uint32_t*>(remote+557056u+dest*32u);
    auto counter=flags+1024;
    const uint32_t prev=asc_load_dev(counter);
    if(prev>=65535u) return;
    const uint32_t epoch=prev+1u;
    constexpr ub_ptr<uint8_t> tmp(1,8704,0);
    copy_gm_to_ub(tmp.ptr(),src+(mode==2?i:j)*b,1,b,b,asc_load_l2_cache_mode::NOTALLOC_KEEP);
    asc_sync_notify(PIPE_MTE2,PIPE_MTE3,static_cast<event_t>(0));
    asc_sync_wait(PIPE_MTE2,PIPE_MTE3,static_cast<event_t>(0));
    copy_ub_to_gm(remote+dest*b,tmp.ptr(),1,b,b,asc_store_l2_cache_mode::NOTALLOC_CLEAN);
    asc_sync_notify(PIPE_MTE3,PIPE_S,static_cast<event_t>(0));
    asc_sync_wait(PIPE_MTE3,PIPE_S,static_cast<event_t>(0));
    asc_sync_data_barrier(DSB_DDR);
    asc_store_dev(peer,epoch);
    asc_sync_data_barrier(DSB_DDR);
    uint32_t k=0;
    while(asc_load_dev(flags)!=epoch) if(++k==1000000u){asc_store_dev(counter,65536u+epoch);return;}
    asc_store_dev(peer+512,epoch);
    asc_sync_data_barrier(DSB_DDR);
    k=0;
    while(asc_load_dev(flags+512)!=epoch) if(++k==1000000u){asc_store_dev(counter,131072u+epoch);return;}
    asc_store_dev(counter,epoch);
    asc_sync_data_barrier(DSB_DDR);
}
}
"""
def bench(mode,label,b,buf,table,ext,depth):
    width=b*(64 if mode==2 else 8)
    def sample(rank,k):
        return torch.randint(0,127,(width,),dtype=torch.int8,generator=torch.Generator().manual_seed(818+rank+17*k))
    x=sample(r,0).to('npu')
    y=torch.empty(64*b,dtype=torch.int8,device='npu')
    def call(key):
        if key=='direct':
            ext._run(torch.npu.current_stream().npu_stream,x.data_ptr(),table.data_ptr(),buf.data_ptr(),4*r+mode+4)
        elif mode==2: dist.all_to_all_single(y,x)
        else: dist.all_gather_into_tensor(y,x)
    buf.zero_()
    fence()
    graphs={}
    stream=torch.npu.Stream()
    for key in ('hccl','direct'):
        with torch.npu.stream(stream): call(key)
        fence()
        graph=torch.npu.NPUGraph()
        with torch.npu.graph(graph,stream=stream):
            for _ in range(depth): call(key)
        fence()
        graphs[key]=graph
    buf.zero_()
    fence()
    def check(epoch):
        expected=torch.zeros(buf.numel(),dtype=torch.int8)
        expected[:64*b]=gold
        expected[557056:557056+6144].view(torch.int32)[::8]=epoch
        actual=buf.cpu()
        if not torch.equal(actual,expected):
            raise RuntimeError(('DIRECT_DIFF',r,label,epoch,(actual!=expected).nonzero()[0].item(),
                actual[561152:563200].view(torch.int32)[::8].unique().tolist()))
        assert torch.equal(y.cpu(),gold),('HCCL_DIFF',r,label)
    for epoch,k in enumerate((0,1,0),1):
        x.copy_(sample(r,k))
        gold=torch.cat([sample(i,k).chunk(8)[r] if mode==2 else sample(i,k) for i in range(8)])
        buf[:64*b].fill_(-1)
        y.fill_(-1)
        fence()
        for g in graphs.values(): g.replay()
        fence()
        check(epoch*depth)
    if r==0: print('D2_EXACT',label,depth,flush=True)
    a,z=[torch.npu.Event(enable_timing=True) for _ in range(2)]
    for copies in (32,):
        samples={key:[] for key in graphs}
        for j in range(24):
            for key in (list(graphs) if j%2==0 else list(graphs)[::-1]):
                replay=graphs[key].replay
                fence()
                t=time.perf_counter_ns()
                a.record()
                for _ in range(copies//depth): replay()
                z.record()
                torch.npu.synchronize()
                wall=(time.perf_counter_ns()-t)/1000/copies
                if j>=4: samples[key].append([a.elapsed_time(z)*1000/copies,wall])
        fence()
        epoch=3*depth+24*copies
        check(epoch)
        Path(f'{label}_{depth}_{r}.json').write_text(json.dumps(samples))
        fence()
        if r==0:
            rows=[json.loads(Path(f'{label}_{depth}_{i}.json').read_text()) for i in range(8)]
            for idx,metric in enumerate(('event','wall')):
                vals={key:[max(row[key][j][idx] for row in rows) for j in range(20)] for key in graphs}
                assert all(math.isfinite(v) and v>0 for seq in vals.values() for v in seq)
                h,d=[st.median(vals[key]) for key in ('hccl','direct')]
                print('D2_US',label,depth,metric,'HCCL',round(h,3),'DIRECT',round(d,3),'SAVE',round(h-d,3),
                      'WIN',sum(u>v for u,v in zip(vals['hccl'],vals['direct'])),'/20',flush=True)
        fence()
    del graphs,graph,g,replay
    fence()

def main():
    if not __debug__: raise RuntimeError('enable assertions')
    torch.npu.set_device(r)
    from deep_gemm import _C
    import g6_native
    root=Path(os.environ['DG_NATIVE_FP4_ROOT']).resolve()/'deep_gemm'
    assert Path(_C.__file__).resolve().parent==root and Path(g6_native.__file__).resolve().parent==Path.cwd()
    g6_native.prepare(str(root),CODE)
    print('A4D_JIT',r,flush=True)
    dist.init_process_group('hccl')
    group=dist.group.WORLD
    assert group.size()==8 and group.rank()==r
    v=torch.tensor([r+1],device='npu',dtype=torch.int32)
    dist.all_reduce(v)
    assert v.item()==36
    name=group._get_backend(torch.device('npu')).get_hccl_comm_name(r)
    h=_C.SymmBuffer(r,8,name,688128)
    buf=h.buffer
    ptrs=h.buffer_ptrs
    assert len(ptrs)==8 and ptrs[r]==buf.data_ptr() and buf.numel()==688128
    assert all(p>0 and p%32==0 for p in ptrs)
    assert all(abs(p-q)>=688128 for i,p in enumerate(ptrs) for q in ptrs[:i])
    table=torch.tensor(ptrs,dtype=torch.int64,device='npu')
    fence()
    for mode,(label,b) in enumerate([('INPUT',3264),('MID',8704),('OUTPUT',1536)]):
        for depth in (1,4,16,32):
            bench(mode,label,b,buf,table,g6_native,depth)
    del buf,h
    fence()
    dist.destroy_process_group()
    Path(f'rank{r}.ok').write_text('PASS')
if __name__=='__main__': main()
