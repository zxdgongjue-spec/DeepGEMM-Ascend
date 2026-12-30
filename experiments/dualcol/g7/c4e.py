"""C4E. Compare C4C and C4D local ABBA against historical G4F EP8 event only."""
import csv, json, math, sys
from statistics import mean, median
from pathlib import Path

def audit(c,d):
    if not __debug__ or c.resolve()==d.resolve():
        raise ValueError("Use distinct C and D roots and enable assertions")
    runs=[]
    for root in (c,d):
        for label in ("REF_A","OPT_A","OPT_B","REF_B"):
            arm=root/label
            p,=arm.glob("DC4-G6-D1.*")
            assert (p/"exit_code.txt").read_text().strip()=="0",p
            lines=(p/"bench.log").read_text().splitlines()
            dig=sorted(x for x in lines if x.startswith("G7_DIGEST "))
            assert len(dig)==87 and sum(x.startswith("LOCAL_EXACT ") for x in lines)==261,p
            key=(dig,json.loads((arm/"routes.json").read_text()),
                 (arm/"evidence/g4f_event.csv").read_text())
            if not runs:
                gold=key
            assert key==gold,arm
            runs.append(p)
    plans=sorted(gold[1],key=lambda r:r["seq"])
    hist=list(csv.DictReader(gold[2].splitlines()))
    assert [r["seq"] for r in plans]==sorted(int(r["SEQ"]) for r in hist)==list(range(3,32))
    ep={int(r["SEQ"]):r for r in hist}
    rows=[]
    for plan in plans:
        i=plan["seq"]
        active=sum(x>0 for x in plan["hist256"])
        assert active==int(ep[i]["ACTIVE"]),i
        h=float(ep[i]["EP_US"])
        assert math.isfinite(h) and h>0
        row=dict(seq=i,active=active,hist_ep=h)
        data=[json.loads((p/f"d3_s{i}.json").read_text()) for p in runs]
        for metric in ("event","wall"):
            vals=[]
            for sample in data:
                v=sample[metric]["opt2"]
                assert len(v)==36 and all(math.isfinite(x) and x>0 for x in v),i
                vals.append(median(v))
            cr,co,dr,do=[mean(vals[j+k] for k in off) for j in (0,4) for off in ((0,3),(1,2))]
            for k,x in dict(c_ref=cr,c_opt=co,d_ref=dr,d_opt=do,s1=cr-co,
                            bridge=dr-co,s2=dr-do,cross=cr-do).items():
                row[metric+"_"+k]=x
        row["budget"]=h-row["event_d_opt"]
        rows.append(row)
    with open("routes_c4e.csv","x",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for metric in ("event","wall"):
        def avg(k):
            return mean(r[metric+"_"+k] for r in rows)
        print(metric,"S1 S2 CROSS BRIDGE MAX_ABS_BRIDGE",
              *(round(avg(k),3) for k in ("s1","s2","cross","bridge")),
              round(max(abs(r[metric+"_bridge"]) for r in rows),3))
    print("SEQ ACTIVE HIST_EP LOCAL_D BUDGET_US")
    for r in sorted(rows,key=lambda x:x["budget"]):
        print(r["seq"],r["active"],*(round(r[k],3) for k in ("hist_ep","event_d_opt","budget")))
    print("MEAN_BUDGET_US",round(mean(r["budget"] for r in rows),3))
    for t in (0,10,15,20,25,30):
        print("HIST_BUDGET_GT",t,sum(r["budget"]>t for r in rows),"/29")
    print("G7_C4E_OFFLINE_PASS")

if __name__=="__main__":
    audit(*map(Path,sys.argv[1:]))
