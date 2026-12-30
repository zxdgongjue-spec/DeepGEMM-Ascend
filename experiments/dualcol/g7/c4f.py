"""C4F: fresh full local opt2 traces from C4C REF_A and C4D OPT_A."""
import csv, os, shutil, subprocess, sys
from pathlib import Path
from statistics import median
import c3a

def inspect_trace(path,expected):
    with path.open(encoding="utf-8-sig") as f:
        rd=csv.DictReader(f)
        key=next(k for k in rd.fieldnames if k.lower() in ("name","op name","kernel name"))
        dur=next(k for k in rd.fieldnames if k.lower().startswith("duration") and "us" in k.lower())
        groups={}
        for row in rd:
            name=row[key]
            if "transform_sf" in name:
                name="SF"
            elif "fp8_gemm_impl" in name:
                if "Lj512ELj6144E" in name:
                    name="G1"
                elif "Lj768ELj2048E" in name:
                    name="G2"
                else:
                    raise ValueError(name)
            groups.setdefault(name,[]).append(float(row[dur]))
    counts={k:len(groups.get(k,[])) for k in ("G1","G2","SF")}
    print("TRACE_COUNTS",counts,"FILE",path)
    for k,v in groups.items():
        print("OP",k[:90],"N",len(v),"P50_US",round(median(v),3),"SUM_PER_REPLAY",round(sum(v)/10,3))
    assert counts==dict(G1=10,G2=10,SF=expected),counts

def main():
    c,d,b2,c2,model,dev=sys.argv[1:]
    assert dev in "01234567" and len(dev)==1
    hook=c3a.hook.replace("('g1','g2')","('opt2',)").replace("C3A_","C4F_")
    assert "('opt2',)" in hook
    for label,base,n in (("REF",Path(c)/"REF_A",20),("OPT",Path(d)/"OPT_A",0)):
        print("BEGIN",label,base,flush=True)
        old,=base.glob("DC4-G6-D1.*")
        assert (old/"exit_code.txt").read_text().strip()=="0"
        root=Path.cwd()/label
        root.mkdir()
        src=root/"dualcol"
        shutil.copytree(base,src,ignore=shutil.ignore_patterns("DC4-G6-D1.*","__pycache__"))
        folder=src/"d1"
        test=folder/"local_test.py"
        perf=folder/"local_perf.py"
        s=test.read_text()
        assert s.count("[16,9,5]")==1 and "G7_DIGEST" in s
        assert "scheduler.hpp" in (folder/"run.sh").read_text()
        assert (src/"fp8_gemm.hpp").read_text().count("row_sf.batch(")==int(n==0)
        test.write_text(s.replace("[16,9,5]","[16,9,5,26,4]"))
        perf.write_text(perf.read_text()+hook)
        for p in (test,perf):
            compile(p.read_text(),str(p),"exec")
        env=dict(os.environ,D1_LOCAL_DEV=dev,D3_PERF="1",D1_ALL="0",D1_PREP_ONLY="0")
        subprocess.run(["bash",str(folder/"run.sh"),str(root),b2,c2,model],env=env,check=True)
        run,=root.glob("DC4-G6-D1.*")
        lines=(run/"bench.log").read_text().splitlines()
        dig=sorted(x for x in lines if x.startswith("G7_DIGEST "))
        assert len(dig)==15 and sum(x.startswith("LOCAL_EXACT ") for x in lines)==45
        if label=="REF":
            gold=dig
        assert gold==dig
        for seq in (16,9,5,26,4):
            assert f"D3_EXACT {seq} opt2" in lines
            path,=(run/f"pipe_s{seq}").rglob("kernel_details.csv")
            print("C4F_CASE",label,seq)
            inspect_trace(path,n)
    print("G7_C4F_OPT2_TRACE_PASS")

if __name__=="__main__":
    if not __debug__: raise RuntimeError("Enable assertions")
    main()
