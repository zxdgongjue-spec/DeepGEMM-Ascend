"""C4G2: isolated single-device row-SFA host and matching C4D device kernel."""
import hashlib, os, shutil, subprocess, sys
from pathlib import Path
from direct import edit

def build(g1,src):
    for name,h in [
        ("probe.cpp","c7a1af87f1383097f71803b895ea92dda4363577b90b497789d6267bf3407d19"),
        ("build.sh","75c0445769065d595c21b7c054d68c20a29f657afd54eefc822ab17cac24a702"),
        ("private/csrc/apis/gemm.hpp","e9b370511df1f28c9cff60d4531191166696aab53ae7fab8e2c2d4a6ec654de0"),
        ("private/csrc/jit_kernels/fp8_gemm.hpp","75be1f0b3b2d2ba2f2a62d0fd712dcc3a3e8f55127796617ac7568198b271d57")]:
        assert hashlib.sha256((g1/name).read_bytes()).hexdigest()==h,name
    shutil.copytree(g1/"private","private")
    t=(g1/"probe.cpp").read_text()
    t=edit(t,"// Compile the complete host call, but do not expose launch from this CPU probe.",
           "static bool ready=false;")
    t=edit(t,"    check_sf(s,g,n,k);","""    TORCH_CHECK(ready, "DC_NOT_READY");
    check_sf(s,g,n,k);
    TORCH_CHECK(w.dim()==3 && a.dim()==2 && y.dim()==2 && ends.dim()==1 &&
                ends.is_contiguous() && ends.scalar_type()==at::kInt, "DC_RANK");
    TORCH_CHECK(sw.dim()==3 && sw.scalar_type()==at::kShort && sw.size(0)==g &&
                sw.size(1)==n && sw.size(2)==k/64 && sw.stride(0)==n*(k/64) &&
                sw.stride(1)==1 && sw.stride(2)==n, "DC_SFB");""")
    t=edit(t,'    m.def("check_sf",&check_sf);','''    m.def("prepare",[](const std::string& root){
        TORCH_CHECK(!ready,"DC_ALREADY_READY");
        deep_gemm::init_jit("dc_row_sfa_v1",root);
        deep_gemm::runtime->set_num_sms(32);
        ready=true;
    });
    m.def("run",&dc_gemm_row_sfa_v1);''')
    Path("probe.cpp").write_text(t)
    sh=edit((g1/"build.sh").read_text(),"python3 test_host.py",
            """python3 -c 'import torch,torch_npu,dc_row_v1 as x; assert callable(x.run) and callable(x.prepare)'""")
    Path("build.sh").write_text(sh.replace("dc_sf_probe","dc_row_v1"))
    subprocess.run(["bash","-n","build.sh"],check=True)
    subprocess.run(["bash","build.sh",str(src)],check=True)
    print("G7_C4G2_BUILD_PASS",flush=True)

def stage(base):
    out=Path("dualcol")
    shutil.copytree(base,out,ignore=shutil.ignore_patterns("DC4-G6-D1.*","__pycache__"))
    hdr=out/"fp8_gemm.hpp"
    f=hdr.read_text()
    assert f.count("row_sf.batch(")==1 and f.count("dcTiles == 2 || dcTiles == 3")>=2
    hdr.write_text("#define DC_ROW_SFA_V1 1\n"+f)
    d=out/"d1"
    p=d/"split.py"
    s,tail=p.read_text().split("# Private ABI:")
    assert tail.count("as_strided")==2
    p.write_text(s+"""
i=src.index('    def grouped(self,a,s,w,y):')
j=src.index('    def first(',i)
src=src[:i]+'''    def grouped(self,a,s,w,y):
        import dc_row_v1
        assert self.tp==8 and (s is self.s1 or s is self.s2)
        dc_row_v1.run(a,s,w[0],w[1],y,self.layout,self.max_m)

'''+src[j:]
assert 'as_strided' not in src
compile(src,'local_dc.py','exec')
Path('local_dc.py').write_text(src)
""")
    test=d/"local_test.py"
    code=edit(test.read_text(),"_C.set_num_sms(32)",'''_C.set_num_sms(32)
import dc_row_v1
assert Path(dc_row_v1.__file__).resolve().parent==Path.cwd()
assert (pkg/"include/deep_gemm/fp8_gemm.hpp").read_text().startswith("#define DC_ROW_SFA_V1 1")
dc_row_v1.prepare(str(pkg))
print("ROW_SFA_READY")''')
    code=edit(code,"        ds.append(d)",'''        ends=d.layout.cpu().tolist()
        counts=[v-256*i for i,v in enumerate(ends)]
        assert len(ends)==d.groups and min(counts)>0 and max(counts)==d.max_m<=64 and sum(counts)==512
        ds.append(d)''')
    test.write_text(code)
    for q in (p,test): compile(q.read_text(),str(q),"exec")
    run=d/"run.sh"
    run.write_text(edit(run.read_text(),"mkdir N jit cache tmp",
        'mkdir N jit cache tmp\ncp "$results"/dc_row_v1*.so .'))
    subprocess.run(["bash","-n",str(run)],check=True)
    return run

def main():
    g1,base,src,b,c,model,dev=sys.argv[1:]
    assert dev in list("01234567")
    g1,base=Path(g1),Path(base)
    assert (g1/"exit_code.txt").read_text().strip()=="0"
    old,=base.glob("DC4-G6-D1.*")
    assert (old/"exit_code.txt").read_text().strip()=="0"
    for name in ("fp8_gemm.hpp","scheduler.hpp","epilogue.hpp"):
        assert (base/name).read_bytes()==(old/"N/deep_gemm/include/deep_gemm"/name).read_bytes()
    def dig(p):
        lines=(p/"bench.log").read_text().splitlines()
        hashes=[x for x in lines if x.startswith("G7_DIGEST ")]
        assert len(hashes)==87 and sum(x.startswith("LOCAL_EXACT ") for x in lines)==261
        return hashes
    gold=dig(old)
    run=stage(base)
    build(g1,src)
    env=dict(os.environ,D1_LOCAL_DEV=dev,D3_PERF="1",D1_ALL="1",D1_PREP_ONLY="0")
    subprocess.run(["bash",str(run),str(Path.cwd()),b,c,model],env=env,check=True)
    new,=Path.cwd().glob("DC4-G6-D1.*")
    assert dig(new)==gold,"C4D_DIGEST_MISMATCH"
    print("G7_C4G2_CROSS_EXACT 87 LOCAL_EXACT 261")
    kernels=[q for q in (new/"jit").rglob("kernel.asc") if "DC_ROW_SFA_V1" in q.read_text()]
    assert len(kernels)>=2,kernels
    for q in kernels: print("ROW_JIT",q)
    print("G7_C4G2_DEVICE_PASS")

if __name__=="__main__":
    if not __debug__: raise RuntimeError("Assertions required")
    main()
