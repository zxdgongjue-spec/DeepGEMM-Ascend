"""G8 C1: B2 vs EP, selected routes, unchanged transport and compute kernels."""
import os,sys,csv,statistics as st,shutil,subprocess
from pathlib import Path
import d6b
root=Path.cwd()
ab,ba=map(lambda p:Path(p).resolve(),sys.argv[1:3])
src=ba/'B2/run'
seqs=(4,5,7,13,19,23,25,26,28)
if sys.argv[3]=='stage':
    def ignore(p,names):
        return [n for n in names if n in ('jit','tmp','cache','__pycache__') or n.startswith(('passed_rank','epochs','trace_s')) or (n.startswith('s') and '_r' in n and n.endswith('.json'))] if Path(p)==src else []
    shutil.copytree(src,'run',ignore=ignore)
    os.chdir('run')
    for d in ['tmp','cache']+[f'jit/{i}' for i in range(8)]: Path(d).mkdir(parents=True)
    p=Path('d5_rank.py')
    s=p.read_text()
    a=s.index('    events = {n: [] for n in graphs}')
    b=s.index('    b1_input.finish(seq)',a)
    s=s[:a]+"    if seq in (4,5,7,13,19,23,25,26,28):\n        import torch_npu.profiler as prof\n        dest=Path(f'trace_s{seq}_r{r}').resolve()\n        cfg=prof._ExperimentalConfig(profiler_level=prof.ProfilerLevel.Level2,\n            aic_metrics=prof.AiCMetrics.PipeUtilization)\n        for key in ('ep','opt2'):\n            for _ in range(3):\n                graphs[key].replay()\n            fence()\n        with prof.profile(activities=[prof.ProfilerActivity.CPU,prof.ProfilerActivity.NPU],\n                on_trace_ready=prof.tensorboard_trace_handler(str(dest)),experimental_config=cfg) as session:\n            for key in ('ep','opt2'):\n                fence()\n                with torch.profiler.record_function(f'C1_{seq}_{key}'):\n                    for _ in range(10):\n                        graphs[key].replay()\n                    sync()\n            session.step()\n        fence()\n        check(torch.equal(ref.view(torch.int16),d.output.cpu().view(torch.int16)),f'TRACE_DC_{seq}')\n        check(torch.equal(ref.view(torch.int16),y.cpu().view(torch.int16)),f'TRACE_EP_{seq}')\n        log('C1_TRACE_DONE',seq)\n"+s[b:]
    assert s.count('    log("D5_CASE",seq)')==1
    s=s.replace('    log("D5_CASE",seq)',f'    if seq not in {seqs}: return\n    log("D5_CASE",seq)')
    h=Path('b1_input.py').read_text()
    assert h.count('400<=e<65535')==1
    h=h.replace('400<=e<65535','e==44')
    for f,t in [('c1_rank.py',s),('b1_input.py',h)]:
        compile(t,f,'exec')
        Path(f).write_text(t)
    for name in ('input.asc','dualcol.py','N/deep_gemm/include/deep_gemm/fp8_gemm.hpp'):
        assert Path(name).read_bytes()==(ab/'B2/run'/name).read_bytes()
    print('C1_STATIC_PASS')
else:
    os.chdir('run')
    for i in range(8):
        assert list(map(int,Path(f'passed_rank{i}.txt').read_text().split()))==list(seqs)
        assert Path(f'epochs{i}.txt').read_text().splitlines()==[f'{j} 44' for j in seqs]
    with (ba/'paired.csv').open() as f:
        ref={int(t['seq']):t for t in csv.DictReader(f) if t['metric']=='event'}
    with open('../periods.csv','x') as f:
        w=csv.writer(f)
        w.writerow('seq rank EP B2 G1 MID G2 TAIL_HEAD'.split())
        for j in seqs:
            rows=[]
            for i in range(8):
                p,=Path(f'trace_s{j}_r{i}').rglob('kernel_details.csv')
                v=d6b.parse(p)
                rows.append(v)
                w.writerow([j,i,*v])
            vals=list(map(st.mean,zip(*rows)))
            drift=[round(100*(v/float(ref[j][k])-1),2) for v,k in zip(vals,('EP','B2'))]
            print('C1_US',j,'EP B2 G1 MID G2 TAIL_HEAD',*[round(x,3) for x in vals],'DRIFT_PCT',*drift,'REVIEW' if max(map(abs,drift))>5 else 'OK')
    print('G8_C1_PASS 72 FILES 576 PERIODS')
