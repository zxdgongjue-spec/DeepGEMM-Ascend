"""G8-A3. Counterfactual replay on fixed inputs only. A=input, B=middle, C=output."""
import ast,csv,json,math,os,shutil,statistics as st,subprocess,sys,time
from pathlib import Path
import d5
arms=('base','A','B','C','AB','AC','BC','ABC')

def once(s,a,b):
    assert s.count(a)==1,a
    return s.replace(a,b)

def generate(dc,s):
    lines=dc.splitlines(True)
    calls=sorted((n.lineno,n.end_lineno,ast.unparse(n)) for n in ast.walk(ast.parse(dc))
        if isinstance(n,ast.Call) and ast.unparse(n.func) in ('dist.all_gather_into_tensor','dist.all_to_all_single'))
    assert [x[2] for x in calls]==['dist.all_gather_into_tensor(self.input_recv, packed_x)',
        'dist.all_gather_into_tensor(recv_mid, send)','dist.all_to_all_single(self.recv, send)'],calls
    for mask,(i,j,_) in reversed(list(zip('ABC',calls))):
        indent=' '*(len(lines[i-1])-len(lines[i-1].lstrip()))
        lines[i-1:j]=[indent+f"if '{mask}' not in self.a3_mask:\n"]+['    '+v for v in lines[i-1:j]]
    dc=''.join(lines)
    s=once(s,"for name in ('ep','ref','opt1','opt2'):",f"""arms={arms!r}
    for name in ('ep',)+arms:
        d.a3_mask=name""")
    s=once(s,'lambda arm=name: d.forward(x,p,arm)',"lambda: d.forward(x,p,'opt2')")
    s=once(s,"for arm in ('ref','opt1','opt2'):","for arm in arms:")
    s=once(s,"            graphs[arm].replay()", """            buffers=(d.input_recv,d.g5_mid_recv,d.recv)
            if arm!='base':
                for flag,dst,src in zip('ABC',buffers,saved):
                    if flag in arm:
                        dst.copy_(src)
                fence()
            graphs[arm].replay()""")
    s=once(s,"            if arm=='ref':", """            state=state+(d.sent.cpu().view(torch.int16),)+tuple(t.cpu().contiguous().view(torch.uint8) for t in buffers)
            if arm=='base':
                saved=tuple(t.clone() for t in buffers)
                sync()""")
    s=once(s,'for i in range(40):','for i in range(45):')
    s=once(s,'if i>=8:', 'if i>=9:')
    assert s.count('i%4')==2
    s=s.replace('i%4','i%9')
    for f,v in [('dualcol.py',dc),('d5_rank.py',s)]:
        compile(v,f,'exec')
        Path(f).write_text(v)
    print('A3_STATIC_PASS')

def analyze():
    for i in range(8):
        assert list(map(int,Path(f'passed_rank{i}.txt').read_text().split()))==list(range(3,32))
    with open('../results.csv','x',newline='') as f:
        w=csv.writer(f)
        w.writerow(['metric','seq','ep',*arms])
        for m in ['event','wall']:
            rows=[]
            for seq in range(3,32):
                data=[json.loads(Path(f's{seq}_r{i}.json').read_text())[m] for i in range(8)]
                med={}
                for arm in ('ep',)+arms:
                    xs=[d[arm] for d in data]
                    assert all(len(x)==36 and all(math.isfinite(v) and v>0 for v in x) for x in xs)
                    med[arm]=st.median(map(max,zip(*xs)))
                rows.append(med)
                w.writerow([m,seq,*med.values()])
            avg={k:st.mean(t[k] for t in rows) for k in med}
            for k in arms:
                print('A3_US',m,k,'US',round(avg[k],3),'SAVE',round(avg['base']-avg[k],3),
                      'EP',round(avg['ep'],3),'SPEEDUP',round(avg['ep']/avg[k],4),
                      'WIN_EP',sum(t[k]<t['ep'] for t in rows),'/29')
            print('A3_MARGIN_1.10X',m,round(avg['ep']/1.1-avg['ABC'],3))
    print('G8_A3_COMPLETE')

def main(r,a,model):
    d=r/'DC4-G7-D7-D.TssmxSQV'
    b=r/'DC4-G7-D12.AWMDc31f'
    for p in (a,b,d):
        assert (p/'exit_code.txt').read_text().strip()=='0'
        subprocess.run(['sha256sum','--quiet','-c','source.sha256'],cwd=p,check=True)
    assert (model/'quant_model_weights.safetensors.index.json').is_file()
    shutil.copytree(b/'tp8','run')
    os.chdir('run')
    h=Path('N/deep_gemm/include/deep_gemm/fp8_gemm.hpp')
    for p in (h,Path('dualcol.py'),Path('d5_rank.py'),Path('routes.json')):
        assert (a/p.name).read_bytes()==(d/'OPT/run'/p).read_bytes()
    shutil.copyfile(a/h.name,h)
    generate((a/'dualcol.py').read_text(),(a/'d5_rank.py').read_text())
    for i in range(8): Path('jit',str(i)).mkdir(parents=True)
    for i in ('cache','tmp'): Path(i).mkdir()
    env=dict(os.environ,MODEL=str(model),ASCEND_RT_VISIBLE_DEVICES='0,1,2,3,4,5,6,7',
        DG_NATIVE_FP4_ROOT=str(Path('N').resolve()),PYTHONPATH=str(Path('N').resolve())+os.pathsep+os.getenv('PYTHONPATH',''),
        XDG_CACHE_HOME=str(Path('cache').resolve()),TMPDIR=str(Path('tmp').resolve()),
        OMP_NUM_THREADS='4',PYTHONDONTWRITEBYTECODE='1',HCCL_BUFFSIZE='400',HCCL_OP_EXPANSION_MODE='AIV',D1_ALL='1')
    stable=0
    for j in range(180):
        raw=subprocess.check_output(['npu-smi','info'],text=True,timeout=30)
        Path('devices.log').write_text(raw)
        cards=d5.ready(raw)
        stable=stable+1 if len(cards)==8 else 0
        print('READY',cards,'STABLE',stable)
        if stable==2: break
        time.sleep(10)
    else: raise RuntimeError('STOP_NO_READY_TP8')
    subprocess.run([sys.executable,'-u','-m','torch.distributed.run','--standalone',
                    '--nproc-per-node=8','--max-restarts=0','d5_rank.py'],env=env,check=True)
    analyze()

if __name__=='__main__':
    if not __debug__: raise RuntimeError('enable assertions')
    main(*(Path(x).resolve() for x in sys.argv[1:]))
