#!/usr/bin/env bash
set -eo pipefail
unset PYTHONOPTIMIZE
here=$(cd "$(dirname "$0")" && pwd)
d=$(dirname "$here")
results=${1:?results}
b=${2:?B2}
c=${3:?C2}
export MODEL=${4:?model}
test -s "$MODEL/quant_model_weights.safetensors.index.json"
test "$CANN_HOME" = /usr/local/Ascend/cann-9.3.0.P253
for dir in "$b" "$c"; do
    (cd "$dir" && sha256sum --quiet -c source.sha256 && test "$(cat exit_code.txt)" = 0)
done
grep -qx G6_B2_EXACT_PASS "$b/validation.log"
grep -qx G6_C2_EXACT_PASS "$c/validation.log"
for f in combine.asc combine.cpp; do cmp "$b/$f" "$d/b2/$f"; done
for f in dispatch.asc dispatch.cpp; do cmp "$c/$f" "$d/c2/$f"; done
cmp "$c/c1.asc" "$d/c1/dispatch.asc"
python3 "$d/check_g6.py"
out=$(mktemp -d "$results/DC4-G6-D1.XXXXXXXX")
echo "OUTPUT=$out"
cd "$out"
trap 'rc=$?; echo "$rc" > exit_code.txt; echo "EXIT_CODE=$rc OUTPUT=$out"' EXIT
mkdir N jit cache tmp
cp -aL "$DG_NATIVE_FP4_ROOT/deep_gemm" N/
hdr=N/deep_gemm/include/deep_gemm
command cp -f "$d"/{fp8_gemm.hpp,epilogue.hpp} "$hdr/"
cp "$b"/g6_native*.so "$c"/g6_c2*.so .
cp "$b/combine.asc" "$c"/{c1.asc,dispatch.asc} .
cp "$d"/{activation.py,weight_pair.py,routes.json,g6_combine.py} .
cp "$here/report.py" .
python3 "$here/generate.py" "$out"
python3 -m py_compile *.py
export DC_G6_COMBINE=ref
if [[ -n ${D1_LOCAL_DEV:-} ]]; then
    [[ "$D1_LOCAL_DEV" =~ ^[0-7]$ ]]
    export ASCEND_RT_VISIBLE_DEVICES="$D1_LOCAL_DEV"
    cp "$here"/{split.py,local_test.py} .
    if [[ ${D3_PERF:-0} == 1 ]]; then
        cp "$here/local_perf.py" "$d/evidence/g4f_event.csv" .
        sha256sum g4f_event.csv > historical.sha256
    fi
    python3 split.py
    python3 -m py_compile local_dc.py local_test.py
else
    export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
fi
export DG_NATIVE_FP4_ROOT="$out/N" PYTHONPATH="$out/N:${PYTHONPATH:-}"
export DG_JIT_CACHE_DIR="$out/jit" XDG_CACHE_HOME="$out/cache" TMPDIR="$out/tmp"
export OMP_NUM_THREADS=4 HCCL_BUFFSIZE=400 HCCL_OP_EXPANSION_MODE=AIV
export PYTHONDONTWRITEBYTECODE=1
sha256sum *.py *.asc *.so routes.json "$hdr"/{fp8_gemm,epilogue}.hpp N/deep_gemm/_C*.so > source.sha256
python3 - <<'PY'
import torch, torch_npu, g6_c2, g6_native
from pathlib import Path
for ext in (g6_c2,g6_native):
    assert Path(ext.__file__).resolve().parent==Path.cwd()
    assert callable(ext.prepare) and callable(ext._run)
print('D1_IMPORT_PASS')
PY
if [[ ${D1_PREP_ONLY:-0} == 1 ]]; then echo D1_PREP_ONLY_PASS; exit 0; fi
python3 -u - <<'PY'
import os,re,subprocess,time
from pathlib import Path
wanted=set(map(int,os.environ["ASCEND_RT_VISIBLE_DEVICES"].split(",")))
stable=0
for i in range(360):
    raw=subprocess.check_output(['npu-smi','info'],text=True,timeout=30)
    Path('devices.log').write_text(raw)
    ready=[]
    lines=raw.splitlines()
    for j,line in enumerate(lines[:-1]):
        m=re.search(r'\|\s*([0-7])\s*\|\s*Ascend950DT\s*\|\s*OK\s*\|',line)
        if not m: continue
        k=int(m[1])
        mem=re.findall(r'(\d+)\s*/\s*(\d+)',lines[j+1])
        if mem and int(mem[-1][0])<10000 and re.search(fr'No running processes found in NPU\s+{k}\b',raw):
            ready.append(k)
    stable=stable+1 if wanted.issubset(ready) else 0
    print('READY',ready,'STABLE',stable)
    if stable==2: break
    time.sleep(10)
else: raise SystemExit('STOP_NO_READY_DEVICE')
PY
if [[ -n ${D1_LOCAL_DEV:-} ]]; then
    echo "LOCAL_ONLY DEVICE=$D1_LOCAL_DEV"
    python3 -u local_test.py 2>&1 | tee bench.log
    grep -qx D1_LOCAL_PASS bench.log
    exit 0
fi
python3 -u -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node=8 bench8.py 2>&1 | tee bench.log
grep -q AB8_COMPLETE bench.log
python3 report.py | tee analysis.log
