"""Single logical rank. The true gathered input and midpoint are populated before timing."""
import csv, json, statistics as st, time
from pathlib import Path

def report(seq, data):
    median={k:st.median(v) for k,v in data.items()}
    assert all(len(v)==36 and min(v)>0 for v in data.values())
    print('D3_US',seq,{k:round(v,3) for k,v in median.items()})
    for key in ['ref','opt1','pair']:
        delta=[x-y for x,y in zip(data[key],data['opt2'])]
        print('PAIRED',seq,key,'minus opt2',round(st.median(delta),3),
              'P10',round(sorted(delta)[3],3),'WIN',sum(x>0 for x in delta),'/36')
    with open('g4f_event.csv') as f:
        ep=next(float(x['EP_US']) for x in csv.DictReader(f) if int(x['SEQ'])==seq)
    print('D3_BUDGET',seq,'HIST_EP',ep,'EP_MINUS_PAIR',round(ep-median['pair'],3),
          'EP_MINUS_OPT2',round(ep-median['opt2'],3),
          'OPT2_MINUS_PAIR',round(median['opt2']-median['pair'],3))

def measure(seq,d,p,gold):
    import torch
    sync=torch.npu.synchronize
    assert d.rank==0 and d.g5_direct and d.tp==8
    # D2 ends on A. Keep all 8 compact shards in g5_mid_recv and the G5 prefix intact.
    def g1():
        d.grouped(d.a1,d.s1,d.w1,d.y1)
    def g2():
        d.grouped(d.a2,d.s2,d.w2,d.y2)
    def pair():
        g1()
        g2()
    def full(arm):
        d.first(p,arm)
        return d.second(arm)
    stream=torch.npu.Stream()
    graphs={}
    for name,fn in [('g1',g1),('g2',g2),('pair',pair)]+[
            (arm,lambda a=arm:full(a)) for arm in ('ref','opt1','opt2')]:
        sync()
        with torch.npu.stream(stream):
            for _ in range(4):
                fn()
        sync()
        graph=torch.npu.NPUGraph()
        with torch.npu.graph(graph,stream=stream):
            result=fn()
        sync()
        if name!='g2':
            d.compact.zero_()
        if name!='g1':
            d.y2.fill_(float('nan'))
        if result is not None:
            d.a1.zero_()
            d.s1.fill_(0x7f7f)
            d.y1.zero_()
            d.s2.fill_(0x7f7f)
            result.fill_(float('nan'))
        sync()
        graph.replay()
        sync()
        if name!='g2':
            assert torch.equal(d.compact.cpu(),gold[1]),(seq,name,'compact')
        if name!='g1':
            assert torch.equal(d.y2.index_select(0,d.valid).cpu().view(torch.int16),gold[9]),(seq,name,'gmm2')
        if result is not None:
            assert torch.equal(result.cpu().view(torch.int16),gold[0][:,:768]),(seq,name,'send')
        graphs[name]=(graph,result)
        print('D3_EXACT',seq,name)
    events={k:[] for k in graphs}
    walls={k:[] for k in graphs}
    start,end=[torch.npu.Event(enable_timing=True) for _ in range(2)]
    for i in range(48):
        names=list(graphs)
        if (i//6)%2:
            names.reverse()
        for name in names[i%6:]+names[:i%6]:
            replay=graphs[name][0].replay
            sync()
            t=time.perf_counter_ns()
            start.record()
            for _ in range(10):
                replay()
            end.record()
            sync()
            wall=(time.perf_counter_ns()-t)/10000
            if i>=12:
                events[name].append(start.elapsed_time(end)*100)
                walls[name].append(wall)
    Path(f'd3_s{seq}.json').write_text(json.dumps(dict(event=events,wall=walls)))
    report(seq,events)
    print('D3_WALL',seq,{k:round(st.median(v),3) for k,v in walls.items()})
