"""G7-C2-B. Both arms use C1C dual NZ. Change only G1 issue order after L1 wait.
C2A single segment was not retained (event G1 70.847 -> 71.225 us).
"""
from pathlib import Path
from direct import edit
import nz_g2

def weight_first(f):
    anchor='                // G5-C2 experimental TP8 Compact FP4 input.'
    start='                if constexpr (dcTiles == 2 || dcTiles == 3) {'
    end='                } else {'
    i=f.index(start)
    j=f.index(end,i)
    block=f[i:j]
    assert f.index('asc_sync_wait(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(kL1EventBase + l1_event_idx))') < f.index(anchor) < i
    assert block.count('copy_gm_to_l1<true>')==1
    # Leave the original G2 and generic fallback in place, skipping both for G1.
    f=edit(f,start,'                if constexpr (dcTiles == 2) {\n                    // B already issued.\n                } else if constexpr (dcTiles == 3) {')
    return edit(f,anchor,edit(block,start,'                if constexpr (dcTiles == 2) {')+'                }\n'+anchor)

def driver():
    t=Path(nz_g2.__file__).read_text()
    for a,b in [('both_kernel(f) if opt_arm else nz_kernel(f)','weight_first(both_kernel(f)) if opt_arm else both_kernel(f)'),
                ('prepare(test.read_text(),opt_arm)','prepare(test.read_text(),True)'),
                ('DC4-G7-C1-C.', 'DC4-G7-C2-B.'),('G7_C1C_ABBA_COMPLETE','G7_C2B_ABBA_COMPLETE')]:
        t=edit(t,a,b)
    ns=dict(__file__=__file__,__name__='c2b_driver',weight_first=weight_first)
    exec(compile(t,'c2b_driver','exec'),ns)
    return ns['run']

if __name__=='__main__': driver()()
