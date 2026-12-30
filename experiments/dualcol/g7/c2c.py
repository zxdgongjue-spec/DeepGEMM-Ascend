"""Offline C2C audit of dual NZ reference arms. No hardware counters inferred."""
import json,re,sys,statistics as st
from pathlib import Path

def config(folder):
    found=set()
    for p in (folder/'jit').rglob('kernel.asc'):
        t=p.read_text()
        for m in re.finditer(r'fp8_gemm_impl\s*<([^>]+)>',t):
            a=m[1].split(',')
            try:
                v=tuple(int(re.sub('[uUlL]+$','',x.strip())) for x in a[3:17])
            except ValueError:
                continue
            if len(v)==14 and v[:2]==(512,6144): found.add(v)
        if 'fp8_gemm_impl' in t: print('JIT',p, ' '.join(t[t.index('fp8_gemm_impl'):][:300].split()))
    if len(found)!=1: raise ValueError(('G1_CONFIG',found))
    return found.pop()

def main(root):
    arms=[]
    for label in ('REF_A','REF_B'):
        folder,=(root/label).glob('DC4-G6-D1.*')
        assert (folder/'exit_code.txt').read_text().strip()=='0'
        arms.append(folder)
    v,w=map(config,arms)
    assert v==w
    n,k,bm,bn,bk,mm,mn,mk,l1,l0,sfk,sfs,epi,cores=v
    print('N K BM BN BK MM MN MK L1 L0 SF_K SF_STAGES EPI CORES',*v)
    assert (bm,bn,bk,mm,mn,cores)==(256,256,512,256,128,32) and bk%mk==0
    reuse=bk<=mk*l0
    print('L0A_REUSE_CONDITION',reuse,'K_STEPS',bk//mk,'SLOTS',l0)
    print('SEQ ACTIVE M1_16 M17_32 M33_64 ALIGNED_ROWS TASKS_MIN_MAX LAST_WAVE_USED G1_US')
    plans=json.loads((root/'REF_A/routes.json').read_text())
    assert sorted(x['seq'] for x in plans)==list(range(3,32))
    for p in plans:
        i=p['seq']
        h=[x for x in p['hist256'] if x]
        assert sum(h)==512 and 0<min(h)<=max(h)<=64
        tasks=len(h)*(n//bn)
        t=st.mean(st.median(json.loads((d/f'd3_s{i}.json').read_text())['event']['g1']) for d in arms)
        print(i,len(h),sum(x<=16 for x in h),sum(16<x<=32 for x in h),sum(x>32 for x in h),
              sum((x+15)//16*16 for x in h),f'{tasks//cores}-{(tasks+cores-1)//cores}',tasks%cores or cores,round(t,3))
    print('G7_C2C_AUDIT_PASS')

if __name__=='__main__':
    if not __debug__: raise RuntimeError('Enable assertions')
    main(Path(sys.argv[1]))
