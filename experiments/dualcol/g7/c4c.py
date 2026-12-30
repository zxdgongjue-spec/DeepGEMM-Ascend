"""C4C isolated dual NZ local ABBA. OPT reads row-major S1 in GM directly.
Only use the stride alias with the matching private JIT kernel.
"""
from pathlib import Path
import nz_g2
from direct import edit

def direct_s1(f,d):
    old="""if (!reuse_sfa) copy_gm_to_l1_mx(
                        l1_sfa[l1_sfa_stage_idx], sfa.index(0, k_block_idx * kSFPairsPerKBlock),
                        actual_m, chunk_sf_pairs, kL2CtrlA
                    );"""
    new="""if constexpr (dcTiles == 2) {
                        static_assert(SHAPE_K == 6144 && BLOCK_K == 512);
                        const gm_ptr<int16_t, Major::K> row_sf(shape_sf_k,
                            reinterpret_cast<uintptr_t>(gmem_sfa),
                            static_cast<uint64_t>(shape_m) * shape_sf_k);
                        copy_gm_to_l1_mx(l1_sfa[l1_sfa_stage_idx],
                            row_sf.batch(batch_idx).index(m_idx, sf_idx_base + k_block_idx * kSFPairsPerKBlock),
                            actual_m, chunk_sf_pairs, kL2CtrlA);
                    } else """+old
    p=d/'d1/split.py'
    p.write_text(p.read_text()+"""
# Private ABI: metadata only. Never pass this view to an unmodified GMM.
assert src.count('    def grouped(self,a,s,w,y):')==1
src=src.replace('    def grouped(self,a,s,w,y):','''    def grouped(self,a,s,w,y):
        if s is self.s1:
            assert s.dtype==torch.int16 and s.shape==(self.rows,96) and s.is_contiguous()
            assert w[0].shape[1:]==(512,3072)
            s=s.as_strided(s.shape,(1,self.rows))
        else:
            assert s is self.s2''')
compile(src,'local_dc.py','exec')
Path('local_dc.py').write_text(src)
""")
    return edit(f,old,new)

def driver():
    t=Path(nz_g2.__file__).read_text()
    for a,b in [('both_kernel(f) if opt_arm else nz_kernel(f)','direct_s1(both_kernel(f),d) if opt_arm else both_kernel(f)'),
                ('prepare(test.read_text(),opt_arm)','prepare(test.read_text(),True)'),
                ('DC4-G7-C1-C.', 'DC4-G7-C4-C.'),('G7_C1C_ABBA_COMPLETE','G7_C4C_ABBA_COMPLETE')]:
        t=edit(t,a,b)
    ns=dict(__file__=__file__,__name__='c4c_driver',direct_s1=direct_s1)
    exec(compile(t,'c4c_driver','exec'),ns)
    return ns['run']

if __name__=='__main__': driver()()
