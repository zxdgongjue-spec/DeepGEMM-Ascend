"""C2A: GMM1 NZ 8 x 8192 vs 1 x 65536 bytes. Keep GMM2 and both NZ packers fixed."""
from pathlib import Path
from direct import edit
import nz_g2

def flat(f):
    old="""copy_gm_to_l1<true>(l1b[l1b_stage_idx], nz_b, BLOCK_N, BLOCK_K,
                                        kL2CtrlB, 1, BLOCK_N);"""
    return edit(f,old,"""if constexpr (dcTiles == 2) {
                        static_assert(BLOCK_N == 256 && BLOCK_K == 512 && SHAPE_K == 6144);
                        static_assert(l1b.shape_mn == BLOCK_N);
                        constexpr uint32_t bytes = BLOCK_N * BLOCK_K / 2;
                        asc_set_gm2l1_loop_size(1, 1);
                        asc_set_gm2l1_loop1_stride(0, BLOCK_N * 32);
                        asc_set_gm2l1_loop2_stride(0, 0);
                        asc_copy_gm2l1_align(l1b[l1b_stage_idx].template ptr<uint8_t>(),
                            nz_b.template ptr<uint8_t>(), 1, bytes, 0, 0, false, kL2CtrlB, bytes, bytes);
                    } else {
                        """+old+"""
                    }""")

def driver():
    # Freeze the exact C1C harness, changing only arm selection and output labels.
    t=Path(nz_g2.__file__).read_text()
    for a,b in [('both_kernel(f) if opt_arm else nz_kernel(f)','flat(both_kernel(f)) if opt_arm else both_kernel(f)'),
                ('prepare(test.read_text(),opt_arm)','prepare(test.read_text(),True)'),
                ('DC4-G7-C1-C.', 'DC4-G7-C2-A.'),('G7_C1C_ABBA_COMPLETE','G7_C2A_ABBA_COMPLETE')]:
        t=edit(t,a,b)
    ns=dict(__file__=__file__,__name__='c2a_driver',flat=flat)
    exec(compile(t,'c2a_driver','exec'),ns)
    return ns['run']

if __name__=='__main__': driver()()
