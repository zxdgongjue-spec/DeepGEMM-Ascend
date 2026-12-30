"""G8 A4-C1. Bidirectional peer DMA with host fences. Reuse G6-B2 launch ABI only."""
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
__global__ __vector__ void g6_combine(__gm__ uint8_t* src, __gm__ uint8_t* unused,
                                     __gm__ uint8_t* dst, uint32_t blocks) {
    asc_init();
    const uint32_t i=asc_get_block_idx();
    if (i>=blocks) return;
    constexpr ub_ptr<uint8_t> tmp(1,1024,0);
    copy_gm_to_ub(tmp.ptr(),src+i*1024,1,1024,1024,asc_load_l2_cache_mode::NOTALLOC_KEEP);
    asc_sync_notify(PIPE_MTE2,PIPE_MTE3,static_cast<event_t>(0));
    asc_sync_wait(PIPE_MTE2,PIPE_MTE3,static_cast<event_t>(0));
    copy_ub_to_gm(dst+i*1024,tmp.ptr(),1,1024,1024,asc_store_l2_cache_mode::NOTALLOC_CLEAN);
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
    print('A4C_JIT_READY',rank,flush=True)
    dist.init_process_group('hccl')
    g=dist.group.WORLD
    assert g.size()==2 and g.rank()==rank
    v=torch.tensor([rank+1],device='npu',dtype=torch.int32)
    dist.all_reduce(v)
    assert v.item()==3
    name=g._get_backend(torch.device('npu')).get_hccl_comm_name(rank)
    h=_C.SymmBuffer(rank,2,name,SIZE)
    buf=h.buffer
    local,peer=h.buffer_ptrs[rank],h.buffer_ptrs[1-rank]
    assert local==buf.data_ptr() and buf.numel()==SIZE and buf.dtype==torch.int8
    assert min(peer,local)>0 and abs(peer-local)>=SIZE and local%32==peer%32==0
    fence()
    stream=torch.npu.current_stream().npu_stream
    for epoch in range(4):
        slot=(epoch%2)*STRIDE
        for push in (False,True):
            start=slot+26112
            target=start+69632
            n=69632
            assert target+n<=slot+583168
            def pattern(r):
                return torch.randint(0,127,(n,),dtype=torch.int8,
                    generator=torch.Generator().manual_seed(1234+epoch*4+2*r+int(push)))
            gold=torch.full((SIZE,),-1,dtype=torch.int8)
            gold[start:start+n]=pattern(rank)
            buf.copy_(gold)
            gold[target:target+n]=pattern(1-rank)
            fence()
            src=(local if push else peer)+start
            dst=(peer if push else local)+target
            for offset,blocks in [(0,64),(65536,4)]:
                g6_native._run(stream,src+offset,local,dst+offset,blocks)
            fence()
            actual=buf.cpu()
            if not torch.equal(actual,gold):
                raise RuntimeError(('MISMATCH',rank,epoch,push,(actual!=gold).sum().item()))
            print('DMA_PASS',rank,epoch,'PUSH' if push else 'PULL',flush=True)
            fence()
    del buf,h
    fence()
    dist.destroy_process_group()
    Path(f'rank{rank}.ok').write_text('PASS')
if __name__=='__main__': main()
