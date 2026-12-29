"""Extract the two local stages of the generated D1 code. No HCCL."""
import ast
from pathlib import Path
s=Path('dualcol.py').read_text()
a=s.index('    def forward(')
b=s.index("        assert arm in",a)
c=s.index('        if not fused:',b)
d=s.index('            mid=recv_mid.view(',c)
e=s.index('        else:\n            gate,up=',d)
f=s.index('        if not self.g5_direct:\n\n            self.a2',e)
g=s.index('        dist.all_to_all_single(',f)
src=s[:a].replace('import torch.distributed as dist','logical_rank=0').replace('dist.get_rank()','logical_rank').replace('dist.get_world_size()','8')
src+='''    def first(self,global_probs,arm):
'''+s[b:c]+'''        return self.compact

    def second(self,arm):
        assert self.tiled and self.g5_direct and self.tp==8
        recv_mid=self.g5_mid_recv
        r,b=512,2
        if self.tiled:
'''+s[d:e]+s[f:g]+'''        return send
'''
bench=Path('bench8.py').read_text()
pack=next(x for x in ast.parse(bench).body if isinstance(x,ast.FunctionDef) and x.name=='pack')
src+='\n'+ast.get_source_segment(bench,pack)+'\n'
assert 'dist.' not in src and src.count('self.grouped(')==2
compile(src,'local_dc.py','exec')
Path('local_dc.py').write_text(src)
print('D1_LOCAL_SPLIT_PASS')
