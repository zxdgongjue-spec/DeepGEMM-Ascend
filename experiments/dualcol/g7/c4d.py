"""C4D isolated ABBA: C4C S1 vs S1+S2. Private alias requires matched JIT."""
from pathlib import Path
import nz_g2
from direct import edit
from c4c import direct_s1

def variant(f,d,opt):
    f=direct_s1(f,d)
    if not opt: return f
    f=edit(f, """if constexpr (dcTiles == 2) {
                        static_assert(SHAPE_K == 6144 && BLOCK_K == 512);""",
             """if constexpr (dcTiles == 2 || dcTiles == 3) {
                        static_assert(BLOCK_K == 512 && ((dcTiles == 2 && SHAPE_K == 6144) ||
                                      (dcTiles == 3 && SHAPE_K == 2048)));""")
    p=d/'d1/split.py'
    anchor='            assert s is self.s2'
    p.write_text(edit(p.read_text(),anchor,anchor+"""
            assert s.dtype==torch.int16 and s.shape==(self.rows,32) and s.is_contiguous()
            assert w[0].shape[1:]==(768,1024)
            s=s.as_strided(s.shape,(1,self.rows))"""))
    return f

def driver():
    t=Path(nz_g2.__file__).read_text()
    for a,b in [('both_kernel(f) if opt_arm else nz_kernel(f)','variant(both_kernel(f),d,opt_arm)'),
                ('prepare(test.read_text(),opt_arm)','prepare(test.read_text(),True)'),
                ('DC4-G7-C1-C.', 'DC4-G7-C4-D.'),('G7_C1C_ABBA_COMPLETE','G7_C4D_ABBA_COMPLETE')]:
        t=edit(t,a,b)
    ns=dict(__file__=__file__,__name__='c4d_driver',variant=variant)
    exec(compile(t,'c4d_driver','exec'),ns)
    return ns['run']

if __name__=='__main__': driver()()
