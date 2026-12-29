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
pyinc=$(python3 -c 'import sysconfig;print(sysconfig.get_path("include"))')
torchinc=$(python3 -c 'import torch,pathlib;print(pathlib.Path(torch.__file__).parent/"include")')
ext=$(python3 -c 'import sysconfig;print(sysconfig.get_config_var("EXT_SUFFIX"))')
"${CXX:-g++}" -std=c++20 -O2 -fPIC -shared -fvisibility=hidden -pthread \
    -DTORCH_EXTENSION_NAME=g6_native -I"$pyinc" -I"$torchinc" \
    -I"$CANN_HOME/include" -I"$src/csrc" -I"$pkg/include" \
    -I"$src/third-party/deep-jit/include" -I"$src/third-party/magic_enum/include" \
    combine.cpp -L"$CANN_HOME/lib64" -lascendcl -ldl -o "g6_native$ext" 2>&1 | tee build.log
echo HOST_BUILD_PASS
npu-smi info | tee devices.log
grep -Eq "\\|[[:space:]]*$dev[[:space:]]*\\|[[:space:]]*Ascend950DT[[:space:]]*\\|[[:space:]]*OK[[:space:]]*\\|" devices.log
grep -Eq "No running processes found in NPU $dev([^0-9]|$)" devices.log
python3 -u validate.py 2>&1 | tee validation.log
test "$(grep -c '^B2_EXACT ' validation.log)" = 29
grep -qx G6_B2_EXACT_PASS validation.log
