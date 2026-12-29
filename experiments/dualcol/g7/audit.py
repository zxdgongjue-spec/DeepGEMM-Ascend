"""Read-only runtime and JIT inspection. No torch or device needed."""
import csv,re,sys,hashlib
from pathlib import Path
base=Path(__file__).resolve().parents[1]
run=Path(sys.argv[1]).resolve()
inc=run/'N/deep_gemm/include/deep_gemm'
def show(p,pattern,radius=2):
    data=p.read_bytes()
    print('FILE',p.name,hashlib.sha256(data).hexdigest())
    lines=data.decode().splitlines()
    hits={j for i,x in enumerate(lines) if re.search(pattern,x)
          for j in range(max(0,i-radius),min(i+radius+1,len(lines)))}
    for j in sorted(hits):
        print(j+1,lines[j][:500])
for f in ('fp8_gemm.hpp','epilogue.hpp'):
    if (base/f).read_bytes()!=(inc/f).read_bytes():
        raise SystemExit('HEADER_MISMATCH '+f)
show(inc/'scheduler.hpp',r'get_actual_m|padding_rows|[Pp]sum|[Pp]Sum|actual_m\s*=',4)
show(inc/'fp8_gemm.hpp',r'const auto mad_m|actual_m =|can_reuse_b =|mad\(l0c|aic_insert_padding',2)
show(inc/'mega_moe_w4a4_c6.hpp',r'aligned_valid_m =|mad\(l0c|valid_m <= 128|const uint32_t valid_m =',2)
show(inc/'epilogue.hpp',r'aic_insert_padding_stages|aiv_drain\(|DC_ROWS =',3)
paths=sorted((run/'jit').rglob('kernel.asc'))
print('JIT_COUNT',len(paths))
found=0
for p in paths:
    if 'fp8_gemm_impl' in p.read_text() or 'fp4_gemm.' in str(p):
        print('JIT',p.parent.name)
        show(p,r'fp8_gemm|BLOCK_|MAD_|512|768',4)
        found+=1
if found<2: raise SystemExit('CHECK_JIT_CACHE_PATH')
with (base/'evidence/g6_d3_all.csv').open() as f:
    rows=[{k:float(v) for k,v in r.items()} for r in csv.DictReader(f)]
for comm in (0,10,20):
    for reduction in (10,15,20,25,30):
        n=sum(r['opt2']-r['pair']*reduction/100+comm<r['ep_hist'] for r in rows)
        print('MODEL_ONLY',comm,reduction,n,'/29')
print('G7_A_SOURCE_AUDIT_COMPLETE')
