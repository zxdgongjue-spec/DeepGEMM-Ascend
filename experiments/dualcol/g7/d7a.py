"""CPU address proof for TP8 GMM2 reading compact MX scale pairs from AG.
No assumption of hardware acceptance of unaligned addresses or of speedup.
"""
import csv
import json
import sys
from pathlib import Path

def check(cond, msg):
    if not cond:
        raise ValueError(msg)

def verify(plans):
    check(sorted(p['seq'] for p in plans)==list(range(3,32)), 'route set')
    # Tag each SF int16 with its absolute GM byte offset. Simulate the
    # original slice, reshape [8,2,2,512,2], permute [3,0,1,2,4], scatter.
    old = [[] for _ in range(512)]
    for rank in range(8):
        for tile in range(2):
            for half in range(2):
                for row in range(512):
                    old[row].append(rank*69632+65536+2*((tile*2+half)*512+row))
    results=[]
    for plan in plans:
        seq=plan['seq']
        ids=sum(plan['original_ids'],[])
        hist=[ids.count(i) for i in range(256)]
        check(len(ids)==sum(hist)==512 and hist==plan['hist256'] and max(hist)<=64,seq)
        ms=[n for n in hist if n]
        valid=[g*256+j for g,m in enumerate(ms) for j in range(m)]
        ref=dict(zip(valid,old))
        prefix=misaligned=overread=0
        src,dst=set(),set()
        for group,m in enumerate(ms):
            # One candidate transfer with eight batches. Each batch contains
            # four int16 columns with 512-element pitch, one per rank.
            first=65536+2*prefix
            misaligned+=int(first%32!=0)
            overread+=int(prefix+((m+15)//16)*16>512)
            for batch in range(8):
                for col in range(4):
                    base=first+batch*69632+col*1024
                    check(base+2*m<=batch*69632+65536+(col+1)*1024,seq)
                    for j in range(m):
                        addr=base+2*j
                        pair=batch*4+col
                        check(ref[group*256+j][pair]==addr and addr+2<=557056,seq)
                        # Candidate L1 element index [M//16,32,16].
                        nz=batch*4*16+col*16+(j//16)*32*16+j%16
                        check(nz<256*32 and nz==((j//16)*32+pair)*16+j%16,seq)
                        src.add(addr)
                        dst.add((group,nz))
            prefix+=m
        check(prefix==512 and len(src)==len(dst)==16384,seq)
        results.append([seq,len(ms),misaligned,overread,len(src)])
    return results

def main(tp):
    f=(tp/'N/deep_gemm/include/deep_gemm/fp8_gemm.hpp').read_text()
    dc=(tp/'dualcol.py').read_text()
    for word in ('DC_ROW_SFA_V1','row_sf.batch(', 'G5_RANK_BYTES','G5_PREFIX_BYTES','g5_prefix','69632','557056'):
        check(word in f,word)
    for word in ('self.g5_mid_recv','self.g5_prefix','self.s2','self.valid','.permute(3,0,1,2,4)'):
        check(word in dc,word)
    rows=verify(json.loads((tp/'routes.json').read_text()))
    with open('sf_audit.csv','x',newline='') as f:
        w=csv.writer(f)
        w.writerow(['seq','groups','unaligned32','hypothetical_m16_exceeds_plane','pairs'])
        w.writerows(rows)
    print('D7A_GROUPS',sum(r[1] for r in rows),'UNALIGNED32',sum(r[2] for r in rows),
          'IF_PADDED_M16_EXCEEDS_PLANE',sum(r[3] for r in rows))
    print('D7A_CANDIDATE BATCH 8 GM_STRIDE_BYTES 69632 COL_PITCH_BYTES 1024 L1_BATCH_BLOCKS 4')
    print('G7_D7A_CPU_PASS',len(rows),'ROUTES',sum(r[4] for r in rows),'SF_PAIRS')

if __name__=='__main__':
    main(Path(sys.argv[1]))
