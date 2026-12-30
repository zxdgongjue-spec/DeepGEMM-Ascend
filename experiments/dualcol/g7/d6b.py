"""D6B trace using D5 graphs. Single-node TP8 vs native EP8, isolated D12 copy."""
import os,re,sys,time,subprocess,shutil
from pathlib import Path

def ready(raw):
    lines=raw.splitlines()
    ok=set()
    for j,line in enumerate(lines[:-1]):
        m=re.search(r'\|\s*([0-7])\s*\|\s*Ascend950DT\s*\|\s*(\w+)\s*\|',line)
        if not m: continue
        i,status=m.groups()
        if status=='Critical': raise RuntimeError(('STOP_CRITICAL',i))
        if status!='OK': print("HEALTH",i,status,flush=True)
        mem=re.findall(r'(\d+)\s*/\s*(\d+)',lines[j+1])
        if ((status=='OK' or (os.getenv('D5_ALLOW_WARN_35')=='1' and i in ('3','5') and status=='Warning')) and mem and int(mem[-1][0])<10000
            and int(mem[-1][1])>=90000 and re.search(fr'No running processes found in NPU\s+{i}\b',raw)):
            ok.add(int(i))
    return sorted(ok)

def stage(s):
    a=s.index('    events = {n: [] for n in graphs}')
    b=s.index('def load_ep():',a)
    timing=s[a:b]
    assert all(k in timing for k in ("range(40)", "i>=8", "range(10)", "i%4", "elapsed_time(z)*100"))
    s=s[:a]+"""    if seq in (4,5,9,16,26):
        import torch_npu.profiler as prof
        dest=Path(f'trace_s{seq}_r{r}').resolve()
        cfg=prof._ExperimentalConfig(profiler_level=prof.ProfilerLevel.Level2,
            aic_metrics=prof.AiCMetrics.PipeUtilization)
        for key in ('ep','opt2'):
            for _ in range(3):
                graphs[key].replay()
            fence()
        with prof.profile(activities=[prof.ProfilerActivity.CPU,prof.ProfilerActivity.NPU],
                on_trace_ready=prof.tensorboard_trace_handler(str(dest)),experimental_config=cfg) as session:
            for key in ('ep','opt2'):
                fence()
                with torch.profiler.record_function(f'D6B_{seq}_{key}'):
                    for _ in range(10):
                        graphs[key].replay()
                    sync()
            session.step()
        fence()
        check(torch.equal(ref.view(torch.int16),d.output.cpu().view(torch.int16)),f'TRACE_DC_{seq}')
        check(torch.equal(ref.view(torch.int16),y.cpu().view(torch.int16)),f'TRACE_EP_{seq}')
        log('D6B_TRACE_DONE',seq)
    with open(f'passed_rank{r}.txt','a') as f:
        print(seq,file=f)
    fence()

"""+s[b:]
    s=s.replace('    plan=plans[seq]','    log("D6B_CASE",seq)\n    plan=plans[seq]')
    s=s.replace('            d.a1.zero_()',"""            d.input_recv.zero_()
            d.recv.fill_(float('nan'))
            d.a1.zero_()""")
    s=s.replace('import torch\n',"""os.environ['DG_JIT_CACHE_DIR']=str(Path('jit',os.environ['LOCAL_RANK']).resolve())
import torch
""",1)
    for k in ['D6B_CASE','d.input_recv.zero_()', 'dc_row_v1.prepare(', 'G7_TP8_EXACT',
              'EXACT_{arm}', 'MID_{arm}', 'dist.all_reduce(b)', 'DG_JIT_CACHE_DIR',
              'deep_gemm.fp4_fp4_mega_moe(', 'G7_TP8_COMPLETE']:
        assert s.count(k)==1,k
    compile(s,'d6b_rank.py','exec')
    return s

import csv,statistics as st
from decimal import Decimal

def parse(p):
    with p.open(encoding='utf-8-sig') as f:
        rd=csv.DictReader(f)
        def col(*names):
            return next(k for k in rd.fieldnames if k.strip().lower().replace(' ','') in names)
        n=col('name','opname','kernelname')
        t=col('starttime(us)','starttime(μs)')
        u=col('duration(us)','duration(μs)')
        rows=sorted((Decimal(x[t].strip()),Decimal(x[u].strip()),x[n]) for x in rd)
    ep=[a for a,b,k in rows if 'mega_moe_impl' in k]
    gs=[(a,b,k) for a,b,k in rows if 'fp8_gemm_impl' in k]
    assert len(ep)==10 and len(gs)==20 and ep[-1]<gs[0][0],(p,len(ep),len(gs))
    assert all(tag in k for (_,_,k),tag in zip(gs,['Lj512ELj6144E','Lj768ELj2048E']*10)),p
    # Exclude first replay. Use complete cycles only (indices 1..8).
    out=[]
    for i in range(1,9):
        (a,x,_),(b,y,_),(c,_,_)=gs[2*i:2*i+3]
        assert a<b<c and x>0 and y>0 and ep[i+1]>ep[i]
        out.append([float(v) for v in (ep[i+1]-ep[i],c-a,x,b-a-x,y,c-b-y)])
    return list(map(st.mean,zip(*out)))

def analyze():
    with (Path(os.environ['D6_D5'])/'routes.csv').open() as f:
        base={int(t['seq']):t for t in csv.DictReader(f) if t['metric']=='event'}
    fields=['EP_PERIOD','DC_PERIOD','G1','MID','G2','TAIL_HEAD']
    with open('../periods.csv','x',newline='') as f:
        w=csv.writer(f)
        w.writerow(['seq','rank',*fields])
        for seq in (4,5,9,16,26):
            vals=[]
            for r in range(8):
                p,=Path(f'trace_s{seq}_r{r}').rglob('kernel_details.csv')
                v=parse(p)
                vals.append(v)
                w.writerow([seq,r,*v])
            avg=list(map(st.mean,zip(*vals)))
            print('D6B_US',seq,' '.join(f'{k} {x:.3f}' for k,x in zip(fields,avg)))
            drift=[100*(x/float(base[seq][k])-1) for x,k in zip(avg,('ep','opt2'))]
            print('D6B_DRIFT_PCT',seq,'EP DC',*[round(x,2) for x in drift],
                  'REVIEW' if max(map(abs,drift))>10 else 'OK')

def main(a,b,model):
    d5=Path(os.environ['D6_D5']).resolve()
    assert (d5/'routes.csv').is_file() and 'G7_D5_COMPLETE' in (d5/'controller.log').read_text().splitlines()
    os.environ['D6_D5']=str(d5)
    for p in (a,b):
        assert (p/'exit_code.txt').read_text().strip()=='0'
    assert 'G7_D4_TP8_EXACT_PASS 8 RANKS 29 ROUTES 261 GLOBAL_CHECKS' in (b/'controller.log').read_text().splitlines()
    for i in range(8):
        assert list(map(int,(b/f'run/passed_rank{i}.txt').read_text().split()))==list(range(3,32))
    assert (model/'quant_model_weights.safetensors.index.json').is_file()
    subprocess.run(['sha256sum','--quiet','-c','source.sha256'],cwd=a,check=True)
    shutil.copytree(a/'tp8','run')
    os.chdir('run')
    Path('d6b_rank.py').write_text(stage(Path('bench8.py').read_text()))
    for i in range(8): Path('jit',str(i)).mkdir(parents=True)
    for name in ('cache','tmp'): Path(name).mkdir()
    env=dict(os.environ,MODEL=str(model),ASCEND_RT_VISIBLE_DEVICES='0,1,2,3,4,5,6,7',
        DG_NATIVE_FP4_ROOT=str(Path('N').resolve()),PYTHONPATH=str(Path('N').resolve())+os.pathsep+os.getenv('PYTHONPATH',''),
        XDG_CACHE_HOME=str(Path('cache').resolve()),TMPDIR=str(Path('tmp').resolve()),
        OMP_NUM_THREADS='4',PYTHONDONTWRITEBYTECODE='1',HCCL_BUFFSIZE='400',HCCL_OP_EXPANSION_MODE='AIV',D1_ALL='1')
    print('D6B_STATIC_PASS',flush=True)
    stable=0
    for j in range(180):
        raw=subprocess.check_output(['npu-smi','info'],text=True,timeout=30)
        Path('devices.log').write_text(raw)
        cards=ready(raw)
        stable=stable+1 if len(cards)==8 else 0
        print('READY',cards,'STABLE',stable,flush=True)
        if stable==2: break
        time.sleep(10)
    else: raise RuntimeError('STOP_NO_READY_TP8')
    subprocess.run([sys.executable,'-u','-m','torch.distributed.run','--standalone',
                    '--nproc-per-node=8','--max-restarts=0','d6b_rank.py'],env=env,check=True)
    for i in range(8):
        assert list(map(int,Path(f'passed_rank{i}.txt').read_text().split()))==list(range(3,32)),i
    analyze()
    print('G7_D6B_COMPLETE')

if __name__=='__main__':
    if not __debug__: raise RuntimeError('Enable assertions')
    main(*(Path(x).resolve() for x in sys.argv[1:]))
