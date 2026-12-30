"""D5 graph benchmark. Single-node TP8 vs native EP8, isolated D12 copy."""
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
    s=s[:a]+timing+"""    with open(f'passed_rank{r}.txt','a') as f:
        print(seq,file=f)
    fence()

"""+s[b:]
    s=s.replace('    plan=plans[seq]','    log("D5_CASE",seq)\n    plan=plans[seq]')
    s=s.replace('            d.a1.zero_()',"""            d.input_recv.zero_()
            d.recv.fill_(float('nan'))
            d.a1.zero_()""")
    s=s.replace('import torch\n',"""os.environ['DG_JIT_CACHE_DIR']=str(Path('jit',os.environ['LOCAL_RANK']).resolve())
import torch
""",1)
    for k in ['D5_CASE','d.input_recv.zero_()', 'dc_row_v1.prepare(', 'G7_TP8_EXACT',
              'EXACT_{arm}', 'MID_{arm}', 'dist.all_reduce(b)', 'DG_JIT_CACHE_DIR',
              'deep_gemm.fp4_fp4_mega_moe(', 'G7_TP8_COMPLETE']:
        assert s.count(k)==1,k
    compile(s,'d5_rank.py','exec')
    return s

def analyze():
    import statistics as st,math,json,csv
    rows=[]
    for seq in range(3,32):
        data=[json.loads(Path(f's{seq}_r{i}.json').read_text()) for i in range(8)]
        for metric in ('event','wall'):
            med={}
            for arm in ('ep','ref','opt1','opt2'):
                v=[o[metric][arm] for o in data]
                assert all(len(x)==32 and all(math.isfinite(t) and t>0 for t in x) for x in v)
                med[arm]=st.median(map(max,zip(*v)))
            save=med['ep']-med['opt2']
            rows.append(dict(seq=seq,metric=metric,**med,save_us=save,reduction_pct=100*save/med['ep']))
            print("D5_US",metric,seq,"EP",round(med['ep'],3),"OPT2",round(med['opt2'],3),"SAVE",round(save,3))
    with open('../routes.csv','x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for metric in ('event','wall'):
        part=[t for t in rows if t['metric']==metric]
        ep,dc=[st.mean(t[k] for t in part) for k in ('ep','opt2')]
        print("D5_SUMMARY",metric,"EP",round(ep,3),"OPT2",round(dc,3),
              "SAVE_US",round(ep-dc,3),"REDUCTION_PCT",round(100*(1-dc/ep),3),
              "SPEEDUP",round(ep/dc,4),"WIN",sum(t['save_us']>0 for t in part),"/29")

def main(a,b,model):
    for p in (a,b):
        assert (p/'exit_code.txt').read_text().strip()=='0'
    assert 'G7_D4_TP8_EXACT_PASS 8 RANKS 29 ROUTES 261 GLOBAL_CHECKS' in (b/'controller.log').read_text().splitlines()
    for i in range(8):
        assert list(map(int,(b/f'run/passed_rank{i}.txt').read_text().split()))==list(range(3,32))
    assert (model/'quant_model_weights.safetensors.index.json').is_file()
    subprocess.run(['sha256sum','--quiet','-c','source.sha256'],cwd=a,check=True)
    shutil.copytree(a/'tp8','run')
    os.chdir('run')
    Path('d5_rank.py').write_text(stage(Path('bench8.py').read_text()))
    for i in range(8): Path('jit',str(i)).mkdir(parents=True)
    for name in ('cache','tmp'): Path(name).mkdir()
    env=dict(os.environ,MODEL=str(model),ASCEND_RT_VISIBLE_DEVICES='0,1,2,3,4,5,6,7',
        DG_NATIVE_FP4_ROOT=str(Path('N').resolve()),PYTHONPATH=str(Path('N').resolve())+os.pathsep+os.getenv('PYTHONPATH',''),
        XDG_CACHE_HOME=str(Path('cache').resolve()),TMPDIR=str(Path('tmp').resolve()),
        OMP_NUM_THREADS='4',PYTHONDONTWRITEBYTECODE='1',HCCL_BUFFSIZE='400',HCCL_OP_EXPANSION_MODE='AIV',D1_ALL='1')
    print('D5_STATIC_PASS',flush=True)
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
                    '--nproc-per-node=8','--max-restarts=0','d5_rank.py'],env=env,check=True)
    for i in range(8):
        assert list(map(int,Path(f'passed_rank{i}.txt').read_text().split()))==list(range(3,32)),i
    analyze()
    print('G7_D5_COMPLETE')

if __name__=='__main__':
    if not __debug__: raise RuntimeError('Enable assertions')
    main(*(Path(x).resolve() for x in sys.argv[1:]))
