"""G8 A4-A. CPU source contract audit and candidate symmetric slot arithmetic."""
from pathlib import Path
import hashlib,sys
if not __debug__: raise RuntimeError('enable assertions')
repo,src,run=map(Path,sys.argv[1:])
inc='deep_gemm/include/deep_gemm/'
rules={
'csrc/backends/hccl.hpp':['HcclCommMemReg(', 'HcclChannelAcquire(', 'HcclChannelGetRemoteMems(', 'candidate->leased','selected->leased = true'],
'csrc/apis/mega_moe.hpp':['HCCLSymmetricBuffer::acquire(','.sub_(buffer_ptrs[rank_idx])','def_readonly("buffer"', 'def_readonly("buffer_ptrs"'],
'deep_gemm/mega/inference.py':['_C.SymmBuffer(', 'get_hccl_comm_name(', 'dist.barrier(group)','def destroy('],
inc+'layout/sym_buffer.hpp':['struct SymBuffer','+ offsets[dst_rank_idx]'],
inc+'mega_moe_w4a4_c6.hpp':['sym_buffer.offsets','advance_dispatch_pull =','SymBuffer::map(buffer, src_rank_idx','copy_gm_to_ub(ub_pull_token','advance_combine_push =','copy_ub_to_gm(dst, ub_push_token','kCombinePushRetiredID','kPayloadRetiredID','comm::wait_until(']}
issues=[]
for rel,keys in rules.items():
    ref=(repo/rel).read_bytes()
    for tag,root in [('git',repo),('native',src),('D7D',run)]:
        if tag=='D7D' and rel.startswith('csrc/'): continue
        p=root/rel
        if not p.is_file():
            issues.append((tag,rel,'missing'))
            continue
        data=p.read_bytes()
        lines=data.decode().splitlines()
        print(tag,rel,hashlib.sha256(data).hexdigest(),'MATCH' if data==ref else 'DIFF')
        for key in keys:
            hits=[i for i,l in enumerate(lines,1) if key in l]
            if hits: print('SITE',tag,hits[0],key)
            else: issues.append((tag,rel,key))
# A4 mapping probe only. Eight slot-local tokens, rank-major middle, token-major output.
q=8*3264
mid=q+8*69632
end=mid+8*8*768*2
stride=(end+4096+4095)//4096*4096
for n in (2,8):
    bases=[(10+i*3)*stride for i in range(n)]
    for dst in range(n):
        areas=[]
        for t in range(8): areas.append((t*3264,3264))
        for i in range(8):
            areas.extend([(q+i*69632,65536),(q+i*69632+65536,4096)])
            areas.extend((mid+(t*8+i)*1536,1536) for t in range(8))
        pos=0
        for a,b in sorted(areas):
            assert pos==a and a%32==b%32==0
            pos+=b
            for base in bases:
                for slot in (0,1):
                    addr=base+slot*stride+a+(bases[dst]-base)
                    assert addr==bases[dst]+slot*stride+a and a+b<=end
        assert pos==end and end+4096<=stride
    print('A4A_LAYOUT',n,'INPUT',0,'MID',q,'OUTPUT',mid,'CONTROL',end,'STRIDE',stride,'DOUBLE',stride*2)
for issue in issues: print('REVIEW',*issue)
if issues: raise SystemExit('A4A_SOURCE_REVIEW')
print('G8_A4A_CPU_PASS')
