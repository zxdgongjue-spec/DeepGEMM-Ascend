"""G8-A4-B: verify HCCL lease and local slot lifetime. Peer DMA is A4-C."""
import gc, os, sys
from datetime import timedelta
from pathlib import Path
import torch, torch_npu
import torch.distributed as dist

STRIDE=688128
SIZE=2*STRIDE
def fence():
    torch.npu.synchronize()
    dist.barrier()
    torch.npu.synchronize()

def probe(C,rank,name,epoch):
    handle=C.SymmBuffer(rank,2,name,SIZE)
    buf=handle.buffer
    ptrs=tuple(handle.buffer_ptrs)
    fence()
    assert buf.dtype==torch.int8 and buf.shape==(SIZE,) and buf.is_contiguous()
    assert buf.device.index==rank and buf.device.type=='npu'
    assert len(ptrs)==2 and ptrs[rank]==buf.data_ptr()
    assert all(v>0 and v%32==0 for v in ptrs) and abs(ptrs[1]-ptrs[0])>=SIZE
    if epoch:
        assert not buf.cpu().any().item(), 'reuse not zeroed'
    buf.fill_(-1)
    gold=torch.full((SIZE,),-1,dtype=torch.int8)
    for slot in range(2):
        for i,(start,end) in enumerate(zip((0,26112,583168,681472),(26112,583168,681472,685568))):
            lo,hi=slot*STRIDE+start,slot*STRIDE+end
            for off in (lo,hi-32):
                addr=buf.data_ptr()+off+(ptrs[1-rank]-ptrs[rank])
                assert addr==ptrs[1-rank]+off and addr%32==0
            tag=1+rank*32+epoch*16+slot*4+i
            buf[lo:hi].fill_(tag)
            gold[lo:hi].fill_(tag)
    assert torch.equal(buf.cpu(),gold)
    fence()
    del buf,handle
    gc.collect()
    fence()
    print('LEASE_PASS',rank,epoch,flush=True)
    return ptrs

def main():
    if not __debug__: raise RuntimeError('enable assertions')
    rank=int(os.environ['LOCAL_RANK'])
    torch.npu.set_device(rank)
    from deep_gemm import _C
    assert Path(_C.__file__).resolve().parent==Path(os.environ['DG_NATIVE_FP4_ROOT']).resolve()/'deep_gemm'
    dist.init_process_group('hccl',timeout=timedelta(seconds=120))
    assert dist.get_world_size()==2 and rank==dist.get_rank()
    x=torch.tensor([rank+1],device='npu',dtype=torch.int32)
    dist.all_reduce(x)
    assert x.item()==3
    group=dist.group.WORLD
    name=group._get_backend(torch.device('npu')).get_hccl_comm_name(rank)
    a=probe(_C,rank,name,0)
    b=probe(_C,rank,name,1)
    assert a==b,'lease mapping changed'
    fence()
    dist.destroy_process_group()
    Path(f'rank{rank}.ok').write_text('PASS\n')
    print('G8_A4B_RANK_PASS',rank,flush=True)

if __name__=='__main__': main()
