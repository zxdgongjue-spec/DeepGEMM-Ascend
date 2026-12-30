"""D4 correctness only. Single-node TP8 vs native EP8, isolated D12 copy."""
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
        mem=re.findall(r'(\d+)\s*/\s*(\d+)',lines[j+1])
        if (status=='OK' and mem and int(mem[-1][0])<10000
            and int(mem[-1][1])>=90000 and re.search(fr'No running processes found in NPU\s+{i}\b',raw)):
            ok.add(int(i))
    return sorted(ok)

def stage(s):
    a=s.index('    events = {n: [] for n in graphs}')
    b=s.index('def load_ep():',a)
    s=s[:a]+"""    with open(f'passed_rank{r}.txt','a') as f:
        print(seq,file=f)
    fence()

"""+s[b:]
    s=s.replace('    plan=plans[seq]','    log("D4_CASE",seq)\n    plan=plans[seq]')
    s=s.replace('            d.a1.zero_()',"""            d.input_recv.zero_()
            d.recv.fill_(float('nan'))
            d.a1.zero_()""")
    s=s.replace('import torch\n',"""os.environ['DG_JIT_CACHE_DIR']=str(Path('jit',os.environ['LOCAL_RANK']).resolve())
import torch
""",1)
    for k in ['D4_CASE','d.input_recv.zero_()', 'dc_row_v1.prepare(', 'G7_TP8_EXACT',
              'EXACT_{arm}', 'MID_{arm}', 'dist.all_reduce(b)', 'DG_JIT_CACHE_DIR',
              'deep_gemm.fp4_fp4_mega_moe(', 'G7_TP8_COMPLETE']:
        assert s.count(k)==1,k
    compile(s,'d4_rank.py','exec')
    return s

def main(a,b,model):
    for p in (a,b):
        assert (p/'exit_code.txt').read_text().strip()=='0'
    assert 'G7_D3_SIM_PASS 87 DIGESTS 261 GRAPH_CHECKS' in (b/'controller.log').read_text().splitlines()
    assert (model/'quant_model_weights.safetensors.index.json').is_file()
    subprocess.run(['sha256sum','--quiet','-c','source.sha256'],cwd=a,check=True)
    shutil.copytree(a/'tp8','run')
    os.chdir('run')
    Path('d4_rank.py').write_text(stage(Path('bench8.py').read_text()))
    for i in range(8): Path('jit',str(i)).mkdir(parents=True)
    for name in ('cache','tmp'): Path(name).mkdir()
    env=dict(os.environ,MODEL=str(model),ASCEND_RT_VISIBLE_DEVICES='0,1,2,3,4,5,6,7',
        DG_NATIVE_FP4_ROOT=str(Path('N').resolve()),PYTHONPATH=str(Path('N').resolve())+os.pathsep+os.getenv('PYTHONPATH',''),
        XDG_CACHE_HOME=str(Path('cache').resolve()),TMPDIR=str(Path('tmp').resolve()),
        OMP_NUM_THREADS='4',PYTHONDONTWRITEBYTECODE='1',HCCL_BUFFSIZE='400',HCCL_OP_EXPANSION_MODE='AIV',D1_ALL='1')
    print('D4_STATIC_PASS',flush=True)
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
                    '--nproc-per-node=8','--max-restarts=0','d4_rank.py'],env=env,check=True)
    for i in range(8):
        assert list(map(int,Path(f'passed_rank{i}.txt').read_text().split()))==list(range(3,32)),i
    print('G7_D4_TP8_EXACT_PASS 8 RANKS 29 ROUTES 261 GLOBAL_CHECKS')

if __name__=='__main__':
    if not __debug__: raise RuntimeError('Enable assertions')
    main(*(Path(x).resolve() for x in sys.argv[1:]))
