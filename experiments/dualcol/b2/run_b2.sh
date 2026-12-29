#!/usr/bin/env bash
set -eo pipefail
unset PYTHONOPTIMIZE
here=$(cd "$(dirname "$0")" && pwd)
src=$(realpath "${1:?pass native32 src}")
dev=${2:-6}
[[ $dev =~ ^[0-7]$ ]]
out=$(mktemp -d "${RESULTS:-/tmp}/DC4-G6-B2.XXXXXXXX")
echo "OUTPUT=$out"
trap 'rc=$?; echo "$rc" > "$out/exit_code.txt"; echo "EXIT_CODE=$rc OUTPUT=$out"' EXIT
cd "$out"
mkdir jit cache tmp
export ASCEND_RT_VISIBLE_DEVICES="$dev" OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
export DG_JIT_CACHE_DIR="$out/jit" XDG_CACHE_HOME="$out/cache" TMPDIR="$out/tmp"
pkg="$DG_NATIVE_FP4_ROOT/deep_gemm"
simd="$pkg/include/deep_gemm/simd/mega_moe.hpp"
grep -q 'vf_combine_reduce' "$simd"
test -s "$src/csrc/jit/jit.hpp"
cp "$here"/{combine.asc,combine.cpp,validate.py} .
cp "$here"/../{routes.json,g6_combine.py,check_g6.py} .
sha256sum *.py *.asc *.cpp routes.json "$simd" "$src/csrc/jit/jit.hpp" > source.sha256
python3 check_g6.py
python3 -m py_compile validate.py
python3 - <<'PY' > host.paths
import sysconfig, torch, torch_npu
from pathlib import Path
print(sysconfig.get_path("include"))
print(Path(torch.__file__).resolve().parent)
print(Path(torch_npu.__file__).resolve().parent)
print(int(torch._C._GLIBCXX_USE_CXX11_ABI))
print(sysconfig.get_config_var("EXT_SUFFIX"))
PY
mapfile -t paths < host.paths
test "${#paths[@]}" = 5
pyinc=${paths[0]}
pt=${paths[1]}
npu=${paths[2]}
abi=${paths[3]}
ext=${paths[4]}
[[ $abi =~ ^[01]$ && $ext == *.so ]]
echo "TORCH=$pt TORCH_NPU=$npu ABI=$abi"
for file in "$npu/include/torch_npu/csrc/core/npu/NPUStream.h" \
    "$npu/lib/libtorch_npu.so" "$pt/include/pybind11/pybind11.h" \
    "$pt/lib/libc10.so" "$pt/lib/libtorch_cpu.so" "$pt/lib/libtorch.so" \
    "$pt/lib/libtorch_python.so" "$pyinc/Python.h"; do
    test -s "$file" || { echo "MISSING=$file"; exit 2; }
done
echo HOST_DEPS_PASS
"${CXX:-g++}" -std=c++20 -O2 -fPIC -shared -fvisibility=hidden -pthread \
    -DTORCH_EXTENSION_NAME=g6_native -D_GLIBCXX_USE_CXX11_ABI="$abi" \
    -I"$pyinc" -I"$pt/include" -I"$pt/include/torch/csrc/api/include" \
    -I"$CANN_HOME/include" -I"$npu/include" -I"$npu/include/third_party/acl/inc" \
    -I"$src/csrc" -I"$pkg/include" \
    -I"$src/third-party/deep-jit/include" -I"$src/third-party/magic_enum/include" \
    combine.cpp -L"$CANN_HOME/lib64" -L"$npu/lib" -L"$pt/lib" \
    -Wl,-rpath,"$npu/lib:$pt/lib:$CANN_HOME/lib64" \
    -ltorch_npu -ltorch_python -ltorch -ltorch_cpu -lc10 -lascendcl -ldl \
    -o "g6_native$ext" 2>&1 | tee build.log
echo HOST_BUILD_PASS
python3 - <<'PY'
import torch, torch_npu, g6_native
from pathlib import Path
assert Path(g6_native.__file__).resolve().parent == Path.cwd()
assert callable(g6_native.prepare) and callable(g6_native._run)
print("HOST_EXTENSION_IMPORT_PASS",g6_native.__file__)
PY
npu-smi info | tee devices.log
grep -Eq "\\|[[:space:]]*$dev[[:space:]]*\\|[[:space:]]*Ascend950DT[[:space:]]*\\|[[:space:]]*OK[[:space:]]*\\|" devices.log
grep -Eq "No running processes found in NPU $dev([^0-9]|$)" devices.log
python3 -u validate.py 2>&1 | tee validation.log
test "$(grep -c '^B2_EXACT ' validation.log)" = 29
grep -qx G6_B2_EXACT_PASS validation.log
