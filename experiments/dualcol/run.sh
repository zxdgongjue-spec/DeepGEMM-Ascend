#!/usr/bin/env bash
set -eo pipefail
unset PYTHONOPTIMIZE
study=${3:-g5}
case "$study" in g5|g6) ;; *) echo 'Expected g5 or g6' >&2; exit 2 ;; esac
here=$(cd "$(dirname "$0")" && pwd)
root=$(git -C "$here" rev-parse --show-toplevel)
pkg=$(realpath "${1:?pass path to built deep_gemm package}")
export MODEL=$(realpath "${2:?pass path to model}")
test -s "$MODEL/quant_model_weights.safetensors.index.json"
test -s "$pkg/__init__.py"
compgen -G "$pkg/_C*.so" >/dev/null
base=$(mktemp -d /tmp/dualcol.XXXXXXXX)
echo "OUTPUT=$base"
python3 "$here/audit.py"
if [[ $study == g6 ]]; then
    python3 "$here/check_g6.py"
fi
for mode in REF_A OPT_A OPT_B REF_B; do
    dir=$base/$mode
    mkdir -p "$dir"/{N,jit,cache,tmp}
    cp -aL "$pkg" "$dir/N/deep_gemm"
    cp "$here"/{activation.py,weight_pair.py,bench8.py,routes.json,dualcol.py,g6_combine.py} "$dir/"
    hdr=$dir/N/deep_gemm/include/deep_gemm
    cp "$here"/{fp8_gemm.hpp,epilogue.hpp} "$hdr/"
    if [[ $study == g5 && $mode == REF_* ]]; then
        git -C "$root" show 87c0cfdd66d51c0a8acbbc22f240848852fbcb81:experiments/dualcol/dualcol.py > "$dir/dualcol.py"
        git -C "$root" show 87c0cfdd66d51c0a8acbbc22f240848852fbcb81:experiments/dualcol/fp8_gemm.hpp > "$hdr/fp8_gemm.hpp"
    fi
    (
        cd "$dir"
        export DC_G6_COMBINE=ref
        if [[ $study == g6 && $mode == OPT_* ]]; then
            export DC_G6_COMBINE=single
        fi
        echo "study=$study arm=$mode combine=$DC_G6_COMBINE" | tee variant.log
        export PYTHONPATH="$dir/N:${PYTHONPATH:-}"
        export DG_NATIVE_FP4_ROOT="$dir/N" DG_JIT_CACHE_DIR="$dir/jit"
        export XDG_CACHE_HOME="$dir/cache" TMPDIR="$dir/tmp"
        export OMP_NUM_THREADS=4 HCCL_BUFFSIZE=400 HCCL_OP_EXPANSION_MODE=AIV
        export PYTHONDONTWRITEBYTECODE=1
        sha256sum *.py "$hdr"/{fp8_gemm,epilogue}.hpp N/deep_gemm/_C*.so > manifest.sha256
        npu-smi info > devices.log
        python3 -u -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node=8 bench8.py 2>&1 | tee bench.log
        grep -q AB8_COMPLETE bench.log
    )
done
python3 "$here/compare.py" "$base"
