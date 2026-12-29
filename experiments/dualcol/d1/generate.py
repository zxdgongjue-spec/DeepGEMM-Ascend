"""Build isolated G6-D1 TP8 runner from the frozen G5 harness."""
import hashlib, json, sys, textwrap
from pathlib import Path

if not __debug__:
    raise SystemExit('Assertions required')
root=Path(__file__).resolve().parents[1]
out=Path(sys.argv[1]).resolve()
out.mkdir(exist_ok=True)

def read(name, digest):
    b=(root/name).read_bytes()
    assert hashlib.sha256(b).hexdigest()==digest, name
    return b.decode()

def write(name, src):
    compile(src,name,'exec')
    with (out/name).open('x') as f:
        f.write(src)

s=read('dualcol.py','10ab44168bc53e3f2bae33c46068c16582a4e5a18c63c50a56d1ea93ecbcc2cb')
a=s.index('        active_npu=')
s=s[:a]+'''        assert self.combine_index is None
        rows=compose_rows(valid,inverse.tolist())
        assert sorted(rows)==valid and self.rows<=65536 and max(ms)<=64
        self.plain=torch.tensor(rows,dtype=torch.int32,device=device)
        self.codes=torch.tensor([j | (prefixes[j//256]<<16) for j in rows],
                                dtype=torch.int32,device=device)
        self.sent=torch.empty((64,768),dtype=torch.bfloat16,device=device)
'''+s[a:]
s=s.replace('def forward(self,packed_x,global_probs):','def forward(self,packed_x,global_probs,arm="ref"):')
a=s.index('        routed=self.input_recv')
b=s.index('        # Prepare route',a)
c=s.index('        self.grouped(',b)
s=s[:a]+'''        assert arm in ('ref','opt1','opt2')
        fused=self.c3f_enabled
        assert fused and self.use_vf and self.g3_byte and self.g5_direct
        if arm!='ref':
            import g6_c2
            assert global_probs.dtype==torch.float32 and global_probs.is_contiguous()
            assert all(v.is_contiguous() for v in
                       (self.input_recv,self.a1,self.s1,self.y1,self.y2))
            full=arm=='opt2'
            g6_c2._run(torch.npu.current_stream().npu_stream,self.input_recv.data_ptr(),
                       (self.codes if full else self.plain).data_ptr(),
                       self.a1.data_ptr(),self.s1.data_ptr(),
                       global_probs.data_ptr() if full else 0,
                       self.y1.data_ptr() if full else 0,self.rows)
        else:
'''+textwrap.indent(s[a:b],'    ')+'''        if arm!='opt2':
'''+textwrap.indent(s[b:c],'    ')+s[c:]
a=s.index('        restored = restore(')
b=s.index('        dist.all_to_all_single(',a)
s=s[:a]+'''        if arm!='ref':
            import g6_native
            send=self.sent
            g6_native._run(torch.npu.current_stream().npu_stream,self.y2.data_ptr(),
                           self.plain.data_ptr(),send.data_ptr(),self.rows)
        else:
'''+textwrap.indent(s[a:b],'    ')+s[b:]
write('dualcol.py',s)

s=read('bench8.py','460168eec299ac57e13c0f4a68a9fef74ea3ed88d1d23ff6f734c2f7e19aaf90')
a=s.index('    def dc():')
b=s.index('        fence()',s.index('    for name, fn',a))
s=s[:a]+'''    feed(0)
    stream=torch.npu.Stream()
    graphs={}
    for name in ('ep','ref','opt1','opt2'):
        fn=ep if name=='ep' else lambda arm=name: d.forward(x,p,arm)
        d.y1.zero_()
'''+s[b:]
a=s.index('    previous = None')
b=s.index('    events =',a)
s=s[:a]+'''    first=None
    for step,k in enumerate((0,1,0)):
        feed(k)
        y.fill_(float('nan'))
        sync()
        graphs['ep'].replay()
        sync()
        ref=y.cpu()
        check(torch.isfinite(ref).all().item(),f'FINITE_{seq}_{step}')
        if first is None:
            first=ref.clone()
        else:
            check(torch.equal(first,ref)==(step==2),f'ABA_{seq}_{step}')
        for arm in ('ref','opt1','opt2'):
            d.a1.zero_()
            d.s1.fill_(0x7f7f)
            d.y1.zero_()
            d.y2.fill_(float('nan'))
            d.sent.fill_(float('nan'))
            d.output.fill_(float('nan'))
            fence()
            graphs[arm].replay()
            sync()
            check(torch.equal(ref.view(torch.int16),d.output.cpu().view(torch.int16)),
                  f'EXACT_{arm}_{seq}_{step}')
            state=(d.compact.cpu(),d.y2.index_select(0,d.valid).cpu().view(torch.int16))
            if arm=='ref':
                gold=state
            else:
                check(all(torch.equal(a,b) for a,b in zip(gold,state)),f'MID_{arm}_{seq}_{step}')

'''+s[b:]
s=s.replace('range(36)','range(40)').replace('i>=6','i>=8').replace('order[i%3:]+order[:i%3]','order[i%4:]+order[:i%4]')
s=s.replace('    l1,l2=load_ep()', '''    import g6_c2, g6_native
    pkg=str(Path("N/deep_gemm").resolve())
    for ext in (g6_c2,g6_native):
        assert Path(ext.__file__).resolve().parent==Path.cwd()
    g6_c2.prepare(pkg,Path("c1.asc").read_text(),Path("dispatch.asc").read_text())
    g6_native.prepare(pkg,Path("combine.asc").read_text())
    fence()
    log("D1_JIT_READY")
    l1,l2=load_ep()''')
s=s.replace('for seq in sorted(plans):','for seq in (sorted(plans) if os.environ.get("D1_ALL")=="1" else [16,9,5]):')
write('bench8.py',s)
plans=json.loads((root/'routes.json').read_text())
assert sorted(p['seq'] for p in plans)==list(range(3,32))
for p in plans:
    ids=sum(p['original_ids'],[])
    assert len(ids)==512 and max(map(ids.count,set(ids)))<=64
    for i,e in enumerate(ids):
        g=sorted(set(ids)).index(e)
        j=ids[:i].count(e)
        off=sum(x<e for x in ids)
        code=(off<<16)|(256*g+j)
        assert code<2**31 and (code&65535)==g*256+j and code>>16==off
print("D1_GENERATION_PASS 29")
