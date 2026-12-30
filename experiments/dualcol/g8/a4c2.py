"""A4-C2: per-lane push, epoch publish, bounded device wait, immediate snapshot.
Host fence between rounds. No graph or independent slot reuse claim."""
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
                                     __gm__ uint8_t* snap, uint32_t epoch) {
    asc_init();
    const uint32_t i=asc_get_block_idx();
    if (i>=64) return;
    constexpr ub_ptr<uint8_t> tmp(1,2048,0);
    const uint32_t offset=i*1024u;
    const uint32_t sf=65536u+i*1024u;
    constexpr uint32_t n=69632u;
    const auto flag=reinterpret_cast<__gm__ uint32_t*>(local+655360u+i*32u);
    const auto remote=reinterpret_cast<__gm__ uint32_t*>(peer+655360u+i*32u);
    copy_gm_to_ub(tmp.ptr(),local+offset,1,1024,1024,asc_load_l2_cache_mode::NOTALLOC_KEEP);
    if(i<4) copy_gm_to_ub(tmp.ptr()+1024,local+sf,1,1024,1024,asc_load_l2_cache_mode::NOTALLOC_KEEP);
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
        if(++k==1000000u) return;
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
    print('C2_JIT_READY',rank,flush=True)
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
    stream=torch.npu.current_stream().npu_stream
    gold=torch.full((SIZE,),-1,dtype=torch.int8)
    buf.copy_(gold)
    n=69632
    with open(f'rank{rank}.log','x') as log:
        for epoch in range(1,33):
            start=((epoch-1)%2)*STRIDE+26112
            control=start+655360
            def pattern(r):
                return torch.randint(0,127,(n,),dtype=torch.int8,
                    generator=torch.Generator().manual_seed(1234+epoch*2+r))
            gold[start:start+n]=pattern(rank)
            gold[start+n:start+3*n]=-1
            buf[start:start+3*n].copy_(gold[start:start+3*n])
            fence()
            g6_native._run(stream,local+start,peer+start,local+start+2*n,epoch)
            torch.npu.synchronize()
            actual=buf.cpu()
            payload=pattern(1-rank)
            gold[start+n:start+2*n]=payload
            gold[start+2*n:start+3*n]=payload
            gold[control:control+2048].view(torch.int32)[::8]=epoch
            if not torch.equal(actual,gold):
                bad=(actual!=gold).nonzero().flatten()
                snap=actual[start+2*n:start+3*n]
                raise RuntimeError(('MISMATCH',rank,epoch,'first',bad[0].item(),'count',bad.numel(),
                                    'unwritten_snapshot_bytes',(snap==-1).sum().item()))
            print('C2_PASS',rank,epoch,file=log,flush=True)
            fence()
    del buf,h
    fence()
    dist.destroy_process_group()
    Path(f'rank{rank}.ok').write_text('PASS\n')
    print('C2_RANK_PASS',rank,flush=True)
if __name__=='__main__': main()
