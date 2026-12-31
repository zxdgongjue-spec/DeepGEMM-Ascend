"""A4D3: 8 ranks, alternating slots, ACK after snapshot DMA. Diagnostic timing only."""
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
    auto counter=reinterpret_cast<__gm__ uint32_t*>(base+561152u+i*32u);
    const uint32_t prev=asc_load_dev(counter);
    if(prev>=32u) return;
    const uint32_t epoch=prev+1u;
    const uint32_t width=(mode==2?64u:8u)*b;
    auto snap=src+32u*width+prev*64u*b;
    src+=prev*width;
    base+=(prev%2u)*688128u;
    remote+=(prev%2u)*688128u;
    auto flags=reinterpret_cast<__gm__ uint32_t*>(base+557056u+i*32u);
    auto peer=reinterpret_cast<__gm__ uint32_t*>(remote+557056u+dest*32u);
    uint32_t spins=0;
    while(asc_load_dev(flags+512)!=(epoch>2u?epoch-2u:0u)){
        if(++spins==1000000u){asc_store_dev(counter,131072u+epoch);return;}
    }
    asc_sync_data_barrier(DSB_DDR);
    asc_sync_notify(PIPE_S,PIPE_MTE2,static_cast<event_t>(0));
    asc_sync_wait(PIPE_S,PIPE_MTE2,static_cast<event_t>(0));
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
    asc_sync_data_barrier(DSB_DDR);
    asc_sync_notify(PIPE_S,PIPE_MTE2,static_cast<event_t>(0));
    asc_sync_wait(PIPE_S,PIPE_MTE2,static_cast<event_t>(0));
    copy_gm_to_ub(tmp.ptr(),base+i*b,1,b,b,asc_load_l2_cache_mode::NOTALLOC_KEEP);
    asc_sync_notify(PIPE_MTE2,PIPE_MTE3,static_cast<event_t>(0));
    asc_sync_wait(PIPE_MTE2,PIPE_MTE3,static_cast<event_t>(0));
    copy_ub_to_gm(snap+i*b,tmp.ptr(),1,b,b,asc_store_l2_cache_mode::NOTALLOC_CLEAN);
    asc_sync_pipe(PIPE_MTE3);
    asc_sync_notify(PIPE_MTE3,PIPE_S,static_cast<event_t>(0));
    asc_sync_wait(PIPE_MTE3,PIPE_S,static_cast<event_t>(0));
    asc_sync_data_barrier(DSB_DDR);
    asc_store_dev(peer+512,epoch);
    asc_sync_data_barrier(DSB_DDR);
    asc_store_dev(counter,epoch);
    asc_sync_data_barrier(DSB_DDR);
}
}
"""
def bench(mode,label,b,buf,table,ext):
    n=64*b
    width=n if mode==2 else 8*b
    def sample(p):
        return torch.randint(0,127,(32,width),dtype=torch.int8,
                             generator=torch.Generator().manual_seed(3000+100*mode+p))
    x=sample(r)
    gold=torch.cat([sample(p).chunk(8,1)[r] if mode==2 else sample(p)
                    for p in range(8)],1)
    mem=torch.empty(32*(width+n),device='npu',dtype=torch.int8)
    def reset():
        mem[:x.numel()].copy_(x.flatten())
        mem[x.numel():].fill_(-1)
        buf.zero_()
        fence()
    def call():
        ext._run(torch.npu.current_stream().npu_stream,mem.data_ptr(),
                 table.data_ptr(),buf.data_ptr(),4*r+mode+4)
    reset()
    stream=torch.npu.Stream()
    with torch.npu.stream(stream): call()
    fence()
    graph=torch.npu.NPUGraph()
    with torch.npu.graph(graph,stream=stream): call()
    fence()
    reset()
    a,z=[torch.npu.Event(enable_timing=True) for _ in range(2)]
    a.record()
    for _ in range(32):
        graph.replay()
    z.record()
    torch.npu.synchronize()
    us=a.elapsed_time(z)*1000/32
    fence()
    actual=buf.cpu()
    ct=actual[561152:563200].view(torch.int32)[::8]
    assert ct.tolist()==[32]*64,(label,r,ct.tolist())
    expected=torch.zeros_like(actual)
    for slot,e in enumerate((31,32)):
        block=expected[slot*688128:][:688128]
        block[:n]=gold[e-1]
        block[557056:561152].view(torch.int32)[::8]=e
    expected[561152:563200].view(torch.int32)[::8]=32
    assert torch.equal(actual,expected),('SLOT_DIFF',r,label)
    data=mem.cpu()
    assert torch.equal(data[:x.numel()],x.flatten())
    history=data[x.numel():].view(32,n)
    for t in range(32):
        assert torch.equal(history[t],gold[t]),('SNAP_DIFF',r,label,t+1)
    Path(f'{label}_{r}.json').write_text(json.dumps(dict(rank=r,label=label,epochs=32,
        bytes=gold.numel(),us=us)))
    fence()
    if r==0: print('D3_HISTORY_PASS',label,flush=True)
    del graph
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
    h=_C.SymmBuffer(r,8,name,1376256)
    buf=h.buffer
    ptrs=h.buffer_ptrs
    assert len(ptrs)==8 and ptrs[r]==buf.data_ptr() and buf.numel()==1376256
    assert all(p>0 and p%32==0 for p in ptrs)
    assert all(abs(p-q)>=1376256 for i,p in enumerate(ptrs) for q in ptrs[:i])
    table=torch.tensor(ptrs,dtype=torch.int64,device='npu')
    fence()
    for mode,(label,b) in enumerate([('INPUT',3264),('MID',8704),('OUTPUT',1536)]):
        bench(mode,label,b,buf,table,g6_native)
    del buf,h
    fence()
    dist.destroy_process_group()
    Path(f'rank{r}.ok').write_text('PASS')
if __name__=='__main__': main()
