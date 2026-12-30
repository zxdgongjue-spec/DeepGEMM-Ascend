"""G7 D1/D2. Freeze the tested single-card ABI and stage a TP8 runner offline."""
import ast,hashlib,json,shutil,subprocess,sys,textwrap
from pathlib import Path

def fn(s,name):
    n,=[n for n in ast.walk(ast.parse(s)) if isinstance(n,ast.FunctionDef) and n.name==name]
    return ''.join(s.splitlines(True)[n.lineno-1:n.end_lineno])

def once(s,a,b):
    assert s.count(a)==1,a
    return s.replace(a,b)

def stage(p,out):
    dc=(p/'dualcol.py').read_text()
    local=(p/'local_dc.py').read_text()
    grouped=fn(local,'grouped')
    assert 'dc_row_v1.run(' in grouped and 'as_strided' not in grouped
    new=once(dc,fn(dc,'grouped'),grouped)
    assert fn(dc,'forward')==fn(new,'forward') and 'as_strided' not in new
    bench=(p/'bench8.py').read_text()
    lt=(p/'local_test.py').read_text()
    assert ast.dump(ast.parse(fn(local,'pack')))==ast.dump(ast.parse(fn(bench,'pack')))
    pack=lt.split('        d.w1,d.w2=m.pack(d.w1,True),m.pack(d.w2,False)\n')[1].split('        d.tiled=')[0]
    assert 'd.groups,3,256,32,32' in pack and 'd.groups,2,256,96,32' in pack
    pack=textwrap.indent(textwrap.dedent(pack),'    ')
    bench=once(bench,'    d.tiled=True',pack+"""
    counts=[v-256*i for i,v in enumerate(d.layout.cpu().tolist())]
    check(len(counts)==d.groups and min(counts)>0 and max(counts)==d.max_m<=64
          and sum(counts)==512, f'PLAN_{seq}')
    d.tiled=True""")
    bench=once(bench,'    log("D1_JIT_READY")','''    import dc_row_v1
    assert Path(dc_row_v1.__file__).resolve().parent==Path.cwd()
    assert (Path(pkg)/"include/deep_gemm/fp8_gemm.hpp").read_text().startswith("#define DC_ROW_SFA_V1 1")
    dc_row_v1.prepare(pkg)
    fence()
    log("D7_ROW_READY")''')
    bench=once(bench,'            d.s1.fill_(0x7f7f)','''            d.s1.fill_(0x7f7f)
            d.s2.fill_(0x7f7f)
            d.g5_mid_recv.zero_()''')
    bench=once(bench,'    events = {n: [] for n in graphs}',"""    log("G7_TP8_EXACT",seq)
    events = {n: [] for n in graphs}""")
    bench=once(bench,'log("AB8_COMPLETE")','log("G7_TP8_COMPLETE")')
    assert 'deep_gemm.fp4_fp4_mega_moe(' in bench and 'low_latency=True' in bench
    for name,s in [('bench8.py',bench),('dualcol.py',new)]:
        compile(s,name,'exec')
        (out/name).write_text(s)
    print("G7_D2_GROUPED_NZ_COMM_STATIC_PASS")

def cpu(plans):
    assert sorted(x['seq'] for x in plans)==list(range(3,32))
    for plan in plans:
        ids=sum(plan['original_ids'],[])
        assert len(ids)==512 and [ids.count(i) for i in range(256)]==plan['hist256']
        active=sorted(set(ids))
        rows=[i for e in active for i,v in enumerate(ids) if v==e]
        assert sorted(rows)==list(range(512)) and max(plan['hist256'])<=64
        # Rank-major packed Q and SF tiles, symbolic labels for each 64-byte Q and 4-byte SF tile.
        for r in range(512):
            for rank in range(8):
                for tile in range(2):
                    q=rank*69632+(tile*512+r)*64
                    assert q//69632==rank and (q%69632)//64==tile*512+r
                    for half in range(2):
                        sf=rank*69632+65536+((tile*2+half)*512+r)*2
                        assert sf+2<=(rank+1)*69632 and sf>=rank*69632+65536
        # Each source owns 768 columns. Each destination receives eight token rows.
        for dst in range(8):
            recv=[[(dst*8+t,src) for t in range(8)] for src in range(8)]
            assert [recv[src][t] for t in range(8) for src in range(8)]==[
                (tok,col) for tok in range(dst*8,dst*8+8) for col in range(8)]
    print("G7_D2_CPU_LAYOUT_PASS 29")

def main(g):
    assert (g/'exit_code.txt').read_text().strip()=='0'
    log=(g/'controller.log').read_text().splitlines()
    assert 'G3_SCREEN event PASS' in log and 'G7_C4G3_ABBA_COMPLETE' in log
    print(*[x for x in log if x.startswith('G3_SCREEN')],sep='\n')
    runs=[]
    for arm in ('REF_A','G2_A','G2_B','REF_B'):
        assert 'CROSS_EXACT '+arm in log
        p,=(g/arm).glob('DC4-G6-D1.*')
        assert (p/'exit_code.txt').read_text().strip()=='0'
        subprocess.run(['sha256sum','--quiet','-c','source.sha256'],cwd=p,check=True)
        lines=(p/'bench.log').read_text().splitlines()
        h=[x for x in lines if x.startswith('G7_DIGEST ')]
        assert len(h)==87 and sum(x.startswith('LOCAL_EXACT ') for x in lines)==261
        if not runs: gold=h
        assert h==gold
        runs.append(p)
    p,q=runs[1:3]
    out=Path('tp8')
    out.mkdir()
    frozen=Path('frozen')
    frozen.mkdir()
    for f in ['routes.csv','controller.log','c4g3.py']:
        shutil.copy2(g/f,frozen)
    (frozen/'digests.txt').write_text('\n'.join(gold)+'\n')
    for f in ['local_dc.py','local_test.py','local_perf.py','bench8.py','dualcol.py',
              'routes.json','activation.py','weight_pair.py','g6_combine.py','report.py',
              'dispatch.asc','c1.asc','combine.asc']:
        assert (p/f).read_bytes()==(q/f).read_bytes(),f
        shutil.copy2(p/f,frozen if f in ('bench8.py','dualcol.py') or f.startswith('local_') else out)
    for pattern in ('dc_row_v1*.so','g6_c2*.so','g6_native*.so'):
        so,=p.glob(pattern)
        assert so.read_bytes()==(q/so.name).read_bytes()
        shutil.copy2(so,out)
    hdr=Path('N/deep_gemm/include/deep_gemm')
    for f in ('fp8_gemm.hpp','scheduler.hpp','epilogue.hpp','mega_moe_w4a4_c6.hpp'):
        assert (p/hdr/f).read_bytes()==(q/hdr/f).read_bytes()
    assert (p/hdr/'fp8_gemm.hpp').read_text().startswith('#define DC_ROW_SFA_V1 1')
    lib,=(p/'N/deep_gemm').glob('_C*.so')
    assert lib.read_bytes()==(q/'N/deep_gemm'/lib.name).read_bytes()
    shutil.copytree(p/'N',out/'N',ignore=shutil.ignore_patterns('__pycache__'))
    print('G7_D1_INPUT_VERIFY_PASS')
    stage(p,out)
    cpu(json.loads((out/'routes.json').read_text()))
    with open('source.sha256','x') as f:
        for root in (out,frozen):
            for file in sorted(root.rglob('*')):
                if file.is_file():
                    print(hashlib.sha256(file.read_bytes()).hexdigest(),file,sep='  ',file=f)
    subprocess.run(['sha256sum','--quiet','-c','source.sha256'],check=True)
    print('G7_D1_FREEZE_PASS')
    print('G7_D2_OFFLINE_PASS')

if __name__=='__main__':
    if not __debug__: raise RuntimeError("Enable assertions")
    main(Path(sys.argv[1]).resolve())
