"""C4G1 host-only build probe. Private headers, no changes to installed DeepGEMM.
No device launch API until the matching kernel and plan are bound in G2.
"""
import hashlib, shutil, subprocess, sys
from pathlib import Path

cpp = r'''
#include "apis/gemm.hpp"
using T = torch::Tensor;

static void check_sf(const T& s, int64_t groups, int64_t n, int64_t k) {
    TORCH_CHECK(groups > 0 && groups <= 256, "DC_GROUPS");
    TORCH_CHECK((n==512 && k==6144) || (n==768 && k==2048), "DC_SHAPE");
    TORCH_CHECK(s.scalar_type()==at::kShort, "DC_DTYPE");
    TORCH_CHECK(s.dim()==2 && s.size(0)==groups*256 && s.size(1)==k/64, "DC_SIZE");
    TORCH_CHECK(s.stride(0)==k/64 && s.stride(1)==1, "DC_ROW_MAJOR");
}

// Compile the complete host call, but do not expose launch from this CPU probe.
void dc_gemm_row_sfa_v1(const T& a,const T& s,const T& w,const T& sw,
                        const T& y,const T& ends,int max_m) {
    const auto g=w.size(0), n=w.size(1), k=w.size(2)*2;
    check_sf(s,g,n,k);
    TORCH_CHECK(max_m>0 && max_m<=64 && ends.numel()==g, "DC_PLAN");
    TORCH_CHECK(a.device().type()==c10::DeviceType::PrivateUse1, "DC_DEVICE");
    for (const T* t : {&s,&w,&sw,&y,&ends})
        TORCH_CHECK(t->device()==a.device(), "DC_DEVICE_MISMATCH");
    TORCH_CHECK(a.scalar_type()==at::kChar && w.scalar_type()==at::kChar &&
                y.scalar_type()==at::kBFloat16, "DC_FP4_BF16");
    TORCH_CHECK(a.is_contiguous() && w.is_contiguous() && y.is_contiguous(), "DC_CONTIG");
    TORCH_CHECK(a.size(0)==g*256 && a.size(1)*2==k && y.size(0)==g*256 &&
                y.size(1)==n, "DC_MATRIX");
    deep_gemm::gemm_api::m_grouped_fp8_fp4_gemm_nt_contiguous(
        std::make_pair(a,s),std::make_pair(w,sw),y,ends,std::make_tuple(1,1,32),
        std::nullopt,std::nullopt,"nk",false,true,true,max_m,nullptr);
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m) {
    m.def("check_sf",&check_sf);
}
'''
test = r"""
import torch, torch_npu, dc_sf_probe as mod
from pathlib import Path
assert Path(mod.__file__).resolve().parent==Path.cwd()
assert not hasattr(mod,"dc_gemm_row_sfa_v1")
for n,k in [(512,6144),(768,2048)]:
    x=torch.empty((512,k//64),dtype=torch.int16)
    mod.check_sf(x,2,n,k)
    for t,g,nn,kk,reason in [
        (x.t().contiguous().t(),2,n,k,"DC_ROW_MAJOR"),
        (x.float(),2,n,k,"DC_DTYPE"),
        (x[:-1],2,n,k,"DC_SIZE"),
        (x,0,n,k,"DC_GROUPS"),
        (x,2,n,4096,"DC_SHAPE")]:
        try:
            mod.check_sf(t,g,nn,kk)
        except RuntimeError as e:
            assert reason in str(e),str(e)
        else:
            raise AssertionError(reason)
    print("HOST_CONTRACT_PASS",n,k,"POSITIVE",1,"NEGATIVE",5)
print("G7_C4G1_HOST_PASS")
"""

def generate(src,build):
    dest=Path("private")
    shutil.copytree(src/"csrc",dest/"csrc")
    api=dest/"csrc/apis/gemm.hpp"
    jit=dest/"csrc/jit_kernels/fp8_gemm.hpp"
    t=api.read_text()
    anchor="sfa = layout::transform_sf_into_required_layout("
    assert t.count(anchor)==1
    i=t.index(anchor)
    j=t.index(");",i)+2
    t=t[:i]+"""TORCH_CHECK(gemm_type==GemmType::MGroupedContiguousWithPsumLayout &&
                major_a==Major::K && major_b==Major::K && m==g*256 &&
                ((n==512 && k==6144) || (n==768 && k==2048)), "DC_DESC");
            sfa = sfa_in.value();"""+t[j:]
    assert t.count("sfb = layout::transform_sf_into_required_layout(")==1
    api.write_text(t)
    a,b=jit.read_text().split("static void launch_fp4_gemm(")
    marker="const auto config = select_gemm_config(desc);"
    assert b.count(marker)==1 and b.count('#include <deep_gemm/fp8_gemm.hpp>')==1
    b=b.replace(marker,marker+"""
    TORCH_CHECK(config.block_m==256 && config.block_n==256 && config.block_k==512 &&
                !config.direct_store && config.launch_options.num_blocks.value()==32,
                "DC_CONFIG");""")
    b=b.replace('#include <deep_gemm/fp8_gemm.hpp>',
                '#include <deep_gemm/fp8_gemm.hpp>\n#ifndef DC_ROW_SFA_V1\n#error Missing matched DualCol row SFA header\n#endif')
    b=b.replace('"fp4_gemm"','"dc_fp4_row_sfa_v1"')
    assert 'jit->compile("dc_fp4_row_sfa_v1"' in b
    jit.write_text(a+"static void launch_fp4_gemm("+b)
    Path("probe.cpp").write_text(cpp)
    Path("test_host.py").write_text(test)
    compile(test,"test_host.py","exec")
    part=build[build.index("python3 - <<'PY' > host.paths"):build.index("echo HOST_BUILD_PASS")]
    assert part.count('-I"$src/csrc"')==1 and part.count("dispatch.cpp")==1
    part=part.replace('-I"$src/csrc"','-I"$PWD/private/csrc"').replace("dispatch.cpp","probe.cpp").replace("g6_c2","dc_sf_probe")
    Path("build.sh").write_text('set -eo pipefail\nsrc=$1\npkg=$DG_NATIVE_FP4_ROOT/deep_gemm\n'+part+'python3 test_host.py\n')
    subprocess.run(["bash","-n","build.sh"],check=True)
    for p in (api,jit,Path("probe.cpp"),Path("test_host.py"),Path("build.sh")):
        print(hashlib.sha256(p.read_bytes()).hexdigest(),p)

if __name__=="__main__":
    if not __debug__: raise RuntimeError("Enable assertions")
    src=Path(sys.argv[1]).resolve()
    generate(src,(Path(__file__).resolve().parents[1]/"c2/run_c2.sh").read_text())
    print("G7_C4G1_GENERATION_PASS")
    subprocess.run(["bash","build.sh",str(src)],check=True)
