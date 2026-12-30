"""A4-C3. One replay per epoch. Per-lane READY/ACK, immutable inputs and snapshot history."""
import os
from pathlib import Path
rank=int(os.environ['LOCAL_RANK'])
os.environ['DG_JIT_CACHE_DIR']=str(Path('jit',str(rank)).resolve())
import torch,torch_npu
import torch.distributed as dist
from a4b import SIZE,STRIDE,fence
CODE=r"""
#include <deep_gemm/mega_moe_topology.hpp>
#include <deep_gemm/ascend.hpp>
#include <deep_gemm/layout/mega_moe.hpp>
#include <deep_gemm/simd/mega_moe.hpp>
#include <c_api/cache_ctrl/cache_ctrl.h>
namespace deep_gemm {
__global__ __vector__ void g6_combine(__gm__ uint8_t* local, __gm__ uint8_t* peer,
                                     __gm__ uint8_t* snap, uint32_t rounds) {
    asc_init();
    const uint32_t i=asc_get_block_idx();
    if (i>=64) return;
    constexpr ub_ptr<uint8_t> tmp(1,2048,0);
    const uint32_t offset=i*1024u;
    const uint32_t sf=65536u+i*1024u;
    constexpr uint32_t n=69632u;
    const auto counter=reinterpret_cast<__gm__ uint32_t*>(snap+i*32u);
    const uint32_t prev=asc_load_dev(counter);
    if(prev>=rounds) return;
    const uint32_t epoch=prev+1;
    auto src=snap+2048u+prev*n;
    snap=snap+2048u+(rounds+prev)*n;
    local=local+(prev%2u)*688128u;
    peer=peer+(prev%2u)*688128u;
    const auto flag=reinterpret_cast<__gm__ uint32_t*>(local+655360u+i*32u);
    const auto remote=reinterpret_cast<__gm__ uint32_t*>(peer+655360u+i*32u);
    uint32_t spins=0;
    while(asc_load_dev(flag+512)!=(epoch>2?epoch-2:0u)) {
        if(++spins==1000000u){asc_store_dev(counter,0x10000u+epoch);return;}
    }
    asc_sync_data_barrier(DSB_DDR);
    copy_gm_to_ub(tmp.ptr(),src+offset,1,1024,1024,asc_load_l2_cache_mode::NOTALLOC_KEEP);
    if(i<4) copy_gm_to_ub(tmp.ptr()+1024,src+sf,1,1024,1024,asc_load_l2_cache_mode::NOTALLOC_KEEP);
    asc_sync_notify(PIPE_MTE2,PIPE_MTE3,static_cast<event_t>(0));
    asc_sync_wait(PIPE_MTE2,PIPE_MTE3,static_cast<event_t>(0));
    copy_ub_to_gm(peer+n+offset,tmp.ptr(),1,1024,1024,asc_store_l2_cache_mode::NOTALLOC_CLEAN);
    if(i<4) copy_ub_to_gm(peer+n+sf,tmp.ptr()+1024,1,1024,1024,asc_store_l2_cache_mode::NOTALLOC_CLEAN);
    asc_sync_pipe(PIPE_MTE3);
    asc_sync_notify(PIPE_MTE3,PIPE_S,static_cast<event_t>(0));
    asc_sync_wait(PIPE_MTE3,PIPE_S,static_cast<event_t>(0));
    asc_sync_data_barrier(DSB_DDR);
    asc_store_dev(remote,epoch);
    asc_sync_data_barrier(DSB_DDR);
    uint32_t k=0;
    while(asc_load_dev(flag)!=epoch) {
        if(++k==1000000u){asc_store_dev(counter,0x20000u+epoch);return;}
    }
    asc_sync_data_barrier(DSB_DDR);
    asc_sync_notify(PIPE_S,PIPE_MTE2,static_cast<event_t>(0));
    asc_sync_wait(PIPE_S,PIPE_MTE2,static_cast<event_t>(0));
    copy_gm_to_ub(tmp.ptr(),local+n+offset,1,1024,1024,asc_load_l2_cache_mode::NOTALLOC_KEEP);
    if(i<4) copy_gm_to_ub(tmp.ptr()+1024,local+n+sf,1,1024,1024,asc_load_l2_cache_mode::NOTALLOC_KEEP);
    asc_sync_notify(PIPE_MTE2,PIPE_MTE3,static_cast<event_t>(0));
    asc_sync_wait(PIPE_MTE2,PIPE_MTE3,static_cast<event_t>(0));
    copy_ub_to_gm(snap+offset,tmp.ptr(),1,1024,1024,asc_store_l2_cache_mode::NOTALLOC_CLEAN);
    if(i<4) copy_ub_to_gm(snap+sf,tmp.ptr()+1024,1,1024,1024,asc_store_l2_cache_mode::NOTALLOC_CLEAN);
    asc_sync_pipe(PIPE_MTE3);
    asc_sync_notify(PIPE_MTE3,PIPE_S,static_cast<event_t>(0));
    asc_sync_wait(PIPE_MTE3,PIPE_S,static_cast<event_t>(0));
    asc_sync_data_barrier(DSB_DDR);
    asc_store_dev(remote+512,epoch);
    asc_sync_data_barrier(DSB_DDR);
    asc_store_dev(counter,epoch);
    asc_sync_data_barrier(DSB_DDR);
}
}
"""
def main():
    if not __debug__: raise RuntimeError('enable assertions')
    torch.npu.set_device(rank)
    from deep_gemm import _C
    import g6_native
    root=Path(os.environ['DG_NATIVE_FP4_ROOT']).resolve()/'deep_gemm'
    assert Path(_C.__file__).resolve().parent==root
    assert Path(g6_native.__file__).resolve().parent==Path.cwd()
    Path(f'probe{rank}.asc').write_text(CODE)
    g6_native.prepare(str(root),CODE)
    print('C3_JIT_READY',rank,flush=True)
    dist.init_process_group('hccl')
    g=dist.group.WORLD
    assert g.size()==2 and rank==g.rank()
    v=torch.tensor([rank+1],device='npu',dtype=torch.int32)
    dist.all_reduce(v)
    assert v.item()==3
    name=g._get_backend(torch.device('npu')).get_hccl_comm_name(rank)
    h=_C.SymmBuffer(rank,2,name,SIZE)
    buf=h.buffer
    local,peer=h.buffer_ptrs[rank],h.buffer_ptrs[1-rank]
    assert local==buf.data_ptr() and buf.numel()==SIZE and buf.dtype==torch.int8
    assert min(peer,local)>0 and abs(peer-local)>=SIZE and local%32==peer%32==0
    assert STRIDE==688128 and SIZE==2*STRIDE
    fence()
    n=69632
    rounds=32
    def pattern(r):
        return torch.randint(0,127,(rounds,n),dtype=torch.int8,
                             generator=torch.Generator().manual_seed(990+r))
    own=pattern(rank)
    other=pattern(1-rank)
    init=torch.full((2048+2*n*rounds,),-1,dtype=torch.int8)
    init[:2048]=0
    init[2048:2048+n*rounds]=own.flatten()
    arena=init.to('npu')
    gold=torch.full((SIZE,),-1,dtype=torch.int8)
    for slot in range(2):
        ctl=slot*STRIDE+681472
        gold[ctl:ctl+4096]=0
    buf.copy_(gold)
    fence()
    stream=torch.npu.Stream()
    graph=torch.npu.NPUGraph()
    with torch.npu.graph(graph,stream=stream):
        g6_native._run(torch.npu.current_stream().npu_stream,local+26112,peer+26112,arena.data_ptr(),rounds)
    fence()
    arena.copy_(init)
    buf.copy_(gold)
    fence()
    for _ in range(rounds):
        graph.replay()
    fence()
    actual=arena.cpu()
    seen=actual[:2048].view(torch.int32)[::8].tolist()
    print('C3_COUNTERS',rank,sorted(set(seen)),flush=True)
    assert seen==[rounds]*64,('TIMEOUT_OR_COUNTER',rank,seen)
    init[:2048].view(torch.int32)[::8]=rounds
    assert torch.equal(actual[:2048+n*rounds],init[:2048+n*rounds])
    history=actual[2048+n*rounds:].view(rounds,n)
    with open(f'rank{rank}.log','x') as log:
        for j in range(rounds):
            assert torch.equal(history[j],other[j]),('MISMATCH',rank,j+1)
            print('C3_PASS',rank,j+1,file=log,flush=True)
    for slot in range(2):
        ctl=slot*STRIDE+681472
        gold[ctl:ctl+4096].view(torch.int32)[::8]=rounds-1+slot
        target=slot*STRIDE+26112+n
        gold[target:target+n]=other[rounds-2+slot]
    assert torch.equal(buf.cpu(),gold),('SLOT_OR_FLAG',rank)
    fence()
    del graph
    del buf,h
    fence()
    dist.destroy_process_group()
    Path(f'rank{rank}.ok').write_text('PASS')
    print('C3_RANK_PASS',rank,flush=True)
if __name__=='__main__': main()
