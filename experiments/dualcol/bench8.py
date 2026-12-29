import os
import json
import statistics as st

from datetime import timedelta
from pathlib import Path

import torch
import torch_npu
import torch.distributed as dist

r=int(os.environ["LOCAL_RANK"])

torch.npu.set_device(r)

dev=f"npu:{r}"

import dualcol as m

from deep_gemm import _C

assert (
    Path(_C.__file__).resolve().parent
    ==Path("N/deep_gemm").resolve()
)

dist.init_process_group(
    "hccl",
    timeout=timedelta(seconds=300)
)

assert dist.get_world_size()==8

assert dist.get_rank()==r

sync=torch.npu.synchronize


def fence():

    sync()

    dist.barrier()

    sync()


def check(ok,tag):

    b=torch.tensor(
        [int(not ok)],
        dtype=torch.int32,
        device=dev
    )

    dist.all_reduce(b)

    assert b.item()==0,(
        tag,r,ok
    )

    if r==0:

        print(tag,"PASS",flush=True)


def pack(w,first):

    x,s=w

    def reorder(t):

        g,n,k=t.shape

        assert n%256==0

        return (
            t.reshape(g,2,n//256,128,k)
             .transpose(1,2)
             .contiguous()
             .reshape(g,n,k)
        )

    if first:

        x,s=reorder(x),reorder(s)

    return (
        x,
        s.transpose(1,2)
         .contiguous()
         .transpose(1,2)
    )



import os
import json
import gc
import statistics as st
import time

from pathlib import Path
from contextlib import ExitStack
from safetensors import safe_open
from weight_pair import weight_pair

import deep_gemm

MODEL=Path(os.environ["MODEL"])

rank=r
device=dev

def log(*a):

    if r==0:

        print(*a,flush=True)


def case(seq):

    plan=plans[seq]

    d=m.DualCol(
        plan,
        weights,
        dev
    )

    d.w1,d.w2=(
        pack(d.w1,True),
        pack(d.w2,False)
    )

    d.tiled=True
    d.use_vf=True
    d.c3f_enabled=True
    d.g3_byte=True

    x=torch.empty(
        (8,3264),
        dtype=torch.uint8,
        device=dev
    )

    p=torch.empty(
        (64,8),
        dtype=torch.float32,
        device=dev
    )

    y=torch.empty(
        (8,6144),
        dtype=torch.bfloat16,
        device=dev
    )

    sl=slice(
        8*r,
        8*r+8
    )

    def feed(k):

        gen=torch.Generator().manual_seed(
            42000+seq*10+k
        )

        xx=torch.randn(
            64,6144,
            generator=gen,
            dtype=torch.bfloat16
        )

        p.copy_(
            torch.rand(
                64,8,
                generator=gen
            ).softmax(1).to(
                b.topk_weights.dtype
            )
        )

        q,s=m.quant(
            xx[sl].contiguous().to(dev)
        )

        x.copy_(
            torch.cat((q,s),1)
        )

        b.x.copy_(q.view(torch.int8))

        b.x_sf.copy_(s.view(torch.int16))

        ids=torch.tensor(
            plan["original_ids"][sl],
            dtype=b.topk_idx.dtype,
            device=dev
        )

        assert ids.shape==b.topk_idx.shape

        b.topk_idx.copy_(ids)

        b.topk_weights.copy_(p[sl])

        fence()

    def ep():

        deep_gemm.fp4_fp4_mega_moe(
            y,
            l1,
            l2,
            b,
            low_latency=True
        )

    def dc():

        d.forward(x,p)

    def pair():
        d.grouped(d.a1, d.s1, d.w1, d.y1)
        d.grouped(d.a2, d.s2, d.w2, d.y2)

    feed(0)
    stream = torch.npu.Stream()
    graphs = {}
    for name, fn in [('ep', ep), ('dc', dc), ('pair', pair)]:
        fence()
        with torch.npu.stream(stream):
            for _ in range(6):
                fn()
        fence()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream):
            fn()
        fence()
        graphs[name] = graph

    previous = None
    for k in (0, 1, 0):
        feed(k)
        y.fill_(float('nan'))
        d.output.fill_(float('nan'))
        sync()
        graphs['ep'].replay()
        graphs['dc'].replay()
        sync()
        ref, result = y.cpu(), d.output.cpu()
        check(torch.isfinite(ref).all().item() and
              torch.equal(ref.view(torch.int16), result.view(torch.int16)),
              f'EXACT_{seq}_{k}')
        if previous is not None:
            check(not torch.equal(previous, ref), f'CHANGE_{seq}_{k}')
        previous = ref
        q = d.compact.clone()
        out = d.y2.index_select(0,d.valid)
        d.compact.zero_()
        d.y2.fill_(float('nan'))
        sync()
        graphs['pair'].replay()
        sync()
        check(torch.equal(q.cpu(),d.compact.cpu()) and
              torch.equal(out.cpu(),d.y2.index_select(0,d.valid).cpu()),
              f'PAIR_{seq}_{k}')

    events = {n: [] for n in graphs}
    walls = {n: [] for n in graphs}
    a = torch.npu.Event(enable_timing=True)
    z = torch.npu.Event(enable_timing=True)
    for i in range(36):
        order = list(graphs)
        for n in order[i%3:]+order[:i%3]:
            replay = graphs[n].replay
            fence()
            start = time.perf_counter_ns()
            a.record()
            for _ in range(10):
                replay()
            z.record()
            sync()
            elapsed = (time.perf_counter_ns()-start)/10000
            if i>=6:
                events[n].append(a.elapsed_time(z)*100)
                walls[n].append(elapsed)
    Path(f's{seq}_r{r}.json').write_text(json.dumps(dict(event=events,wall=walls)))
    fence()
    if not r:
        rows=[json.loads(Path(f's{seq}_r{i}.json').read_text()) for i in range(8)]
        for metric in ('event','wall'):
            print(seq,metric,{n:st.median(map(max,zip(*(o[metric][n] for o in rows))))
                              for n in graphs},flush=True)
    fence()


def load_ep():
    index = json.loads(
        (
            MODEL
            / "quant_model_weights.safetensors.index.json"
        ).read_text()
    )

    wm = index["weight_map"]

    LAYER = 3

    first = rank * 32
    last = first + 32

    w13 = torch.empty(
        (32, 4096, 3072),
        dtype=torch.uint8,
    )

    s13 = torch.empty(
        (32, 4096, 192),
        dtype=torch.uint8,
    )

    w2 = torch.empty(
        (32, 6144, 1024),
        dtype=torch.uint8,
    )

    s2 = torch.empty(
        (32, 6144, 64),
        dtype=torch.uint8,
    )

    suffixes = (
        "gate_proj.weight",
        "up_proj.weight",
        "down_proj.weight",
        "gate_proj.weight_scale",
        "up_proj.weight_scale",
        "down_proj.weight_scale",
    )


    def make_key(e, suffix):
        return (
            f"model.layers.{LAYER}.mlp.experts."
            f"{e}.{suffix}"
        )


    keys = [
        make_key(e, suffix)
        for e in range(first, last)
        for suffix in suffixes
    ]

    missing = [
        key for key in keys
        if key not in wm
    ]

    assert not missing, missing[:5]

    shards = sorted({
        wm[key] for key in keys
    })

    log("SHARDS =", len(shards))

    with ExitStack() as stack:

        handles = {
            file: stack.enter_context(
                safe_open(
                    str(MODEL / file),
                    framework="pt",
                    device="cpu",
                )
            )
            for file in shards
        }

        def get(e, suffix):
            key = make_key(e, suffix)
            t = handles[wm[key]].get_tensor(key)
            assert t.dtype == torch.uint8
            return t

        for local, e in enumerate(range(first, last)):

            w13[local, :2048].copy_(
                get(e, "gate_proj.weight")
            )

            w13[local, 2048:].copy_(
                get(e, "up_proj.weight")
            )

            s13[local, :2048].copy_(
                get(e, "gate_proj.weight_scale")
            )

            s13[local, 2048:].copy_(
                get(e, "up_proj.weight_scale")
            )

            w2[local].copy_(
                get(e, "down_proj.weight")
            )

            s2[local].copy_(
                get(e, "down_proj.weight_scale")
            )

            if (local + 1) % 32 == 0:
                log("EXPERTS_LOADED =", local + 1)

    log("REAL_WEIGHT_LOAD = PASS")

    log("NATIVE_TRANSFORM_ENTER")

    pair13 = weight_pair(
        w13,
        s13.reshape(32, 4096, 96, 2),
    )

    pair2 = weight_pair(
        w2,
        s2.reshape(32, 6144, 32, 2),
    )

    pair13 = tuple(t.to(device) for t in pair13)
    pair2 = tuple(t.to(device) for t in pair2)

    del w13, w2, s13, s2

    gc.collect()

    sync()

    l1, l2 = deep_gemm.transform_weights_for_mega_moe(
        pair13,
        pair2,
        native_fp4=True,
    )

    sync()

    assert l1[0].shape == (32, 16, 256, 3072)
    assert l1[1].shape == (32, 16, 96, 256)

    assert l2[0].shape == (32, 24, 256, 1024)
    assert l2[1].shape == (32, 24, 32, 256)

    return l1,l2


try:
    assert _C.mega_moe_compiled_aic()==32
    _C.set_num_sms(32)
    b=deep_gemm.SymmBuffer(group=dist.group.WORLD,num_experts=256,
        num_max_tokens_per_rank=8,num_topk=8,hidden=6144,
        intermediate_hidden=2048,mma_type="fp4xfp4")
    l1,l2=load_ep()
    weights=m.load_dc_weights(MODEL,r,8,dev)
    plans={o["seq"]:o for o in json.loads(Path("routes.json").read_text())}
    with torch.no_grad():
        for seq in sorted(plans):
            case(seq)
            gc.collect()
            sync()
    b.destroy()
    log("AB8_COMPLETE")
finally:
    dist.destroy_process_group()
