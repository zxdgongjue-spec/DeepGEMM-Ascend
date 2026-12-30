"""C4B: fixed-input consumer-only PAIR ablation. Not a dynamic forward."""
import os,sys,subprocess,shutil
from pathlib import Path
block="""
    sync()
    def ready(x,w,width):
        assert x.dtype==torch.int16 and x.shape==(d.rows,width) and x.is_contiguous()
        z=x.t().contiguous().t()
        print('SF_LAYOUT',seq,x.shape,x.stride(),z.stride(),w[1].dtype,w[1].stride())
        assert z.stride()==(1,d.rows) and torch.equal(x,z)
        return z
    s1=ready(d.s1,d.w1,96)
    s2=ready(d.s2,d.w2,32)
    sync()
    def pair(a,b):
        d.grouped(d.a1,a,d.w1,d.y1)
        d.grouped(d.a2,b,d.w2,d.y2)
    stream=torch.npu.Stream()
    graphs={}
    for name,a,b in [('ref',d.s1,d.s2),('s1',s1,d.s2),('s2',d.s1,s2),('both',s1,s2)]:
        with torch.npu.stream(stream):
            for _ in range(4): pair(a,b)
        sync()
        graph=torch.npu.NPUGraph()
        with torch.npu.graph(graph,stream=stream):
            pair(a,b)
        sync()
        graphs[name]=(graph,None)
    for name,(graph,_) in graphs.items():
        d.compact.zero_()
        d.y2.fill_(float('nan'))
        sync()
        graph.replay()
        sync()
        assert torch.equal(d.compact.cpu(),gold[1]),(seq,name,'compact')
        assert torch.equal(d.y2.index_select(0,d.valid).cpu().view(torch.int16),gold[9]),(seq,name,'gmm2')
        print('C4B_EXACT',seq,name)
"""
summary="""
    for metric,data in [('EVENT',events),('WALL',walls)]:
        for name in ('s1','s2','both'):
            v=[x-y for x,y in zip(data['ref'],data[name])]
            assert len(v)==36
            print('C4B_US',seq,metric,name,'REF',round(st.median(data['ref']),3),'OPT',round(st.median(data[name]),3),'SAVE',round(st.median(v),3),'WIN',sum(x>0 for x in v),'/36')
"""
def generate(d):
    p=d/'local_perf.py'
    t=p.read_text()
    t=t[:t.index('    def g1():')]+block+t[t.index('    events={'):t.index('    report(seq,events)')].replace('i//6','i//4').replace('i%6','i%4')+summary
    compile(t,str(p),'exec')
    p.write_text(t)
    p=d/'local_test.py'
    t=p.read_text()
    assert t.count('[16,9,5]')==1 and 'd.groups,3,256,32,32' in t
    t=t.replace('[16,9,5]','[16,9,5,26]')
    compile(t,str(p),'exec')
    p.write_text(t)

if __name__=='__main__':
    if not __debug__: raise RuntimeError('enable assertions')
    base,out,b,c,model,dev=sys.argv[1:]
    root=Path(out).resolve()
    src=root/'dualcol'
    shutil.copytree(base,src,ignore=shutil.ignore_patterns('DC4-G6-D1.*','__pycache__'))
    generate(src/'d1')
    subprocess.run(['bash',str(src/'d1/run.sh'),str(root),b,c,model],check=True,
        env=dict(os.environ,D1_LOCAL_DEV=dev,D3_PERF='1',D1_ALL='0',D1_PREP_ONLY='0'))
    run,=root.glob('DC4-G6-D1.*')
    lines=(run/'bench.log').read_text().splitlines()
    assert sum(x.startswith('C4B_EXACT ') for x in lines)==16
    assert sum(x.startswith('C4B_US ') for x in lines)==24
    print('G7_C4B_PAIR_PASS')
