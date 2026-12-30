"""Profile dual NZ reference graphs after unprofiled timings, one NPU."""
import os,sys,shutil,subprocess,tempfile,csv
from pathlib import Path

hook="""
    import torch_npu
    prof=torch_npu.profiler
    print('METRICS', [x for x in dir(prof.AiCMetrics) if not x.startswith('_')])
    cfg=prof._ExperimentalConfig(profiler_level=prof.ProfilerLevel.Level2,
        aic_metrics=prof.AiCMetrics.PipeUtilization)
    dest=Path(f'pipe_s{seq}').resolve()
    sync()
    with prof.profile(activities=[prof.ProfilerActivity.CPU,prof.ProfilerActivity.NPU],
            on_trace_ready=prof.tensorboard_trace_handler(str(dest)),experimental_config=cfg) as session:
        for name in ('g1','g2'):
            with torch.profiler.record_function(f'C3A_{seq}_{name}'):
                for _ in range(10):
                    graphs[name][0].replay()
                sync()
        session.step()
    print('TRACE_DONE',seq,dest)
"""

def report(p):
    with p.open(encoding='utf-8-sig') as f:
        reader=csv.DictReader(f)
        keys=reader.fieldnames
        print('FIELDS',keys)
        name=next(k for k in keys if k.lower() in ('name','op name','kernel name'))
        rows=[r for r in reader if 'fp8_gemm_impl' in r[name]]
    assert len(rows)==20,(p,len(rows))
    import statistics as st
    for j in (0,10):
        group=rows[j:j+10]
        print('KERNEL',group[0][name][:160])
        assert len({r[name] for r in group})==1
        values={}
        for k in keys:
            if not any(x in k.lower() for x in ('duration','mte','mac','cube','scalar','aicore','aic_','fixpipe')): continue
            try: v=[float(r[k].strip().rstrip('%')) for r in group]
            except (ValueError,AttributeError): continue
            values[k]=round(st.median(v),4)
        print('MEDIAN',values)
        assert any('mte' in k.lower() and v>0 for k,v in values.items()),'NO_VALID_MTE'
    assert rows[0][name]!=rows[-1][name]

def main():
    base,out,b,c,model,dev=sys.argv[1:]
    root=Path(out).resolve()
    src=root/'dualcol'
    shutil.copytree(base,src,ignore=shutil.ignore_patterns('DC4-G6-D1.*','__pycache__'))
    d=src/'d1'
    test=d/'local_test.py'
    t=test.read_text()
    assert 'd.groups,3,256,32,32' in t and 'd.groups,2,256,96,32' in t
    assert t.count('[16,9,5]')==1 and 'scheduler.hpp' in (d/'run.sh').read_text()
    test.write_text(t.replace('[16,9,5]','[16,9,5,26]'))
    perf=d/'local_perf.py'
    perf.write_text(perf.read_text()+hook)
    for p in (test,perf): compile(p.read_text(),str(p),'exec')
    env=dict(os.environ,D1_LOCAL_DEV=dev,D3_PERF='1',D1_ALL='0',D1_PREP_ONLY='0')
    subprocess.run(['bash',str(d/'run.sh'),str(root),b,c,model],env=env,check=True)
    run,=root.glob('DC4-G6-D1.*')
    for seq in (16,9,5,26):
        p,=(run/f'pipe_s{seq}').rglob('kernel_details.csv')
        print('COUNTERS',seq,p)
        report(p)
    print('G7_C3A_PIPE_PASS')

if __name__=='__main__':
    if not __debug__: raise RuntimeError('Enable assertions')
    main()
