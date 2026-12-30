"""G7 D6D: compare observed inter-replay gaps on both arms (no NPU).

A DC cycle goes from G1[i] to G1[i+1]. The gap from the last output
transpose to the next input AG straddles the replay boundary. A period
minus this gap is a residual, not an independently timed fused graph.
No cross-rank clock alignment or causal attribution is assumed.
"""
import csv
import runpy
import sys
from pathlib import Path
from statistics import mean, median, quantiles

lib = runpy.run_path(str(Path(__file__).with_name("d6c.py")))
kernels, require, classify, clip = (lib[k] for k in ("kernels","require","classify","clip"))

def read(p):
    with p.open(newline="") as f:
        return list(csv.DictReader(f))

def split(tasks, lo, hi, expected):
    ops = [(a,b,classify(k)) for a,b,k in clip(tasks,lo,hi)
           if classify(k) not in ("CTRL","GMM")]
    require([k for a,b,k in ops]==expected.split(), (expected,ops))
    # Verify both CSV aliases describe the same interval before removing AIV.
    for i,(a,b,k) in enumerate(ops):
        if k=="AIV":
            u,v,n = ops[i+1]
            require(n in ("AG","A2A") and max(abs(u-a),abs(v-b))<0.001,ops)
    body = [(a,b) for a,b,k in ops if k!="AIV"]
    ticks = [lo]+[x for ab in body for x in ab]+[hi]
    return [b-a for a,b in zip(ticks,ticks[1:])]

MID = "g1_to_ag mid_ag ag_to_slice slice slice_to_trans transpose trans_to_scatter scatter scatter_to_g2".split()
TAIL = "g2_to_combine combine combine_to_a2a a2a a2a_to_out out_layout dc_boundary input_ag ag_to_dispatch dispatch dispatch_to_g1".split()

def audit(p,s,r,base,windows):
    g,tasks = kernels(p)
    ep = [(a,b) for a,b,k in tasks if "mega_moe_impl" in k]
    require(len(ep)==10 and ep[-1][1]<g[0][0],p)
    rows = []
    for i in range(1,9):
        (a,b,_),(c,d,_),(e,_,_) = g[2*i:2*i+3]
        m = split(tasks,b,c,"AIV AG LAYOUT LAYOUT SCATTER")
        t = split(tasks,d,e,"COMBINE AIV A2A LAYOUT AIV AG DISPATCH")
        for phase,parts in (("MID",m),("TAIL_HEAD",t)):
            ctrl = windows[s,r,i,phase]
            require(abs(sum(parts)-float(ctrl["span"]))<1e-5,(s,r,i,phase))
            # Gaps can be slightly negative when timestamps are quantized.
            require(abs(sum(max(0,x) for x in parts[::2])-float(ctrl["uncovered"]))<1e-4,(s,r,i,phase,parts))
        row = dict(seq=s,rank=r,cycle=i,ep_period=ep[i+1][0]-ep[i][0],dc_period=e-a,
                   ep_kernel=ep[i][1]-ep[i][0],ep_boundary=ep[i+1][0]-ep[i][1],
                   g1=b-a,g2=d-c,**dict(zip(MID,m)),**dict(zip(TAIL,t)))
        row["gap"] = row["dc_period"]-row["ep_period"]
        row["boundary_delta"] = row["dc_boundary"]-row["ep_boundary"]
        row["residual_gap"] = row["gap"]-row["boundary_delta"]
        row["sf_ops"] = m[3]+m[5]+m[7]
        row["three_comm"] = m[1]+t[3]+t[7]
        row["signed_other_gaps"] = sum(m[::2])+sum(t[::2])-row["dc_boundary"]
        require(abs(sum(m)+sum(t)+b-a+d-c-row["dc_period"])<1e-6,p)
        rows.append(row)
    for k in ("ep_period","dc_period","g1","g2"):
        require(abs(mean(x[k] for x in rows)-float(base[k.upper()]))<1e-5,(p,k))
    return rows

def main(b,c):
    for f,log,flag in ((b,"controller.log","G7_D6B_COMPLETE"),(c,"analysis.log","G7_D6C_WINDOWS_PASS 40 FILES 640 WINDOWS")):
        require((f/"exit_code.txt").read_text().strip()=="0" and flag in (f/log).read_text().splitlines(),f)
    base = {(int(x["seq"]),int(x["rank"])):x for x in read(b/"periods.csv")}
    windows = {(int(x["seq"]),int(x["rank"]),int(x["cycle"]),x["phase"]):x for x in read(c/"windows.csv")}
    require(len(base)==40 and len(windows)==640,"incomplete")
    rows = []
    for s in (4,5,9,16,26):
        for r in range(8):
            p, = (b/f"run/trace_s{s}_r{r}").rglob("kernel_details.csv")
            rows.extend(audit(p,s,r,base[s,r],windows))
    with open("boundary.csv","x",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    print("FIELD MEAN P10 P50 P90 (us)")
    for k in list(rows[0])[3:]:
        v=[r[k] for r in rows]
        q=quantiles(v,n=10,method="inclusive")
        print(k,*[round(x,4) for x in (mean(v),q[0],median(v),q[8])])
    for field in ("seq","rank"):
        for val in sorted(set(r[field] for r in rows)):
            group=[r for r in rows if r[field]==val]
            print(field,val,*[f"{k}={mean(r[k] for r in group):.3f}" for k in
                ("gap","dc_boundary","ep_boundary","boundary_delta","residual_gap")])
    print("G7_D6D_PASS 320 PERIODS")

if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
