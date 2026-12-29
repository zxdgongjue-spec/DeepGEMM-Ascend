import os
import json
from pathlib import Path
from contextlib import ExitStack

import torch
import torch_npu
import torch.distributed as dist
import deep_gemm as dg

from safetensors import safe_open

from activation import swiglu,quant
from g6_combine import compose_rows, restore

H=6144
I=2048
E=256
K=8
T=64

LAYER=3

FN=dg.m_grouped_fp8_fp4_gemm_nt_contiguous

ALIGN=dg.get_mk_alignment_for_contiguous_layout()

assert ALIGN>0

def log(*args):

    print(
        f"[RANK {dist.get_rank()}]",
        *args,
        flush=True
    )

def load_dc_weights(model,rank,tp,device):

    model=Path(model)

    wm=json.loads(
        (
            model/
            "quant_model_weights.safetensors.index.json"
        ).read_text()
    )["weight_map"]

    assert tp in (2,8)
    assert I%tp==0
    assert H%tp==0

    local_i=I//tp
    local_h=H//tp

    w1=torch.empty(
        E,2*local_i,H//2,
        dtype=torch.uint8
    )

    s1=torch.empty(
        E,2*local_i,H//32,
        dtype=torch.uint8
    )

    w2=torch.empty(
        E,local_h,I//2,
        dtype=torch.uint8
    )

    s2=torch.empty(
        E,local_h,I//32,
        dtype=torch.uint8
    )

    tasks={}

    for e in range(E):

        for proj in [
            "gate_proj",
            "up_proj",
            "down_proj"
        ]:

            for suffix in [
                "weight",
                "weight_scale"
            ]:

                key=(
                    f"model.layers.{LAYER}."
                    f"mlp.experts.{e}."
                    f"{proj}.{suffix}"
                )

                assert key in wm,key

                tasks.setdefault(
                    wm[key],[]
                ).append(
                    (e,proj,suffix,key)
                )

    for filename,items in sorted(tasks.items()):

        with safe_open(
            str(model/filename),
            framework="pt",
            device="cpu"
        ) as f:

            for e,proj,suffix,key in items:

                is_scale=suffix=="weight_scale"

                if proj=="down_proj":

                    n=local_h

                    target=s2 if is_scale else w2

                    dst=target[e]

                else:

                    n=local_i

                    target=s1 if is_scale else w1

                    offset=(
                        0 if proj=="gate_proj"
                        else local_i
                    )

                    dst=target[
                        e,offset:offset+local_i
                    ]

                lo=rank*n
                hi=lo+n

                value=f.get_slice(key)[lo:hi,:]

                assert value.dtype==torch.uint8

                assert value.shape==dst.shape,(
                    key,value.shape,dst.shape
                )

                dst.copy_(value)

    total=sum(
        x.numel()*x.element_size()
        for x in [w1,s1,w2,s2]
    )

    expected=E*20054016//tp

    assert total==expected,(total,expected)

    log(
        "DC_WEIGHT_BYTES",total,
        "WEIGHT_MIB",total/2**20
    )

    return (
        (
            w1.view(torch.int8).to(device),
            s1.view(torch.int16).to(device)
        ),
        (
            w2.view(torch.int8).to(device),
            s2.view(torch.int16).to(device)
        )
    )

class DualCol:

    def __init__(
        self,
        plan,
        weights,
        device
    ):

        self.rank=dist.get_rank()
        self.tp=dist.get_world_size()

        assert self.tp ==8

        self.device=device
        self.local_t=T//self.tp
        self.local_h=H//self.tp
        self.local_i=I//self.tp

        self.seq=int(plan["seq"])

        ids=torch.tensor(
            plan["original_ids"],
            dtype=torch.long
        )

        assert ids.shape==(T,K)

        flat=ids.reshape(-1)

        hist=torch.bincount(
            flat,
            minlength=E
        )

        assert hist.tolist()==plan["hist256"]

        active=torch.nonzero(
            hist>0,
            as_tuple=False
        ).flatten()

        self.active=active.tolist()

        self.groups=len(self.active)

        ms=hist[active].tolist()

        assert sum(ms)==T*K

        self.max_m=max(ms)

        order=torch.argsort(
            flat,
            stable=True
        )

        inverse=torch.argsort(order)

        self.inverse=inverse.to(device)

        self.token_index=(order//K).to(device)

        self.order=order.to(device)

        cursor=0

        ends=[]
        valid=[]

        for m in ms:

            ends.append(cursor+m)

            valid.extend(
                range(cursor,cursor+m)
            )

            cursor+=(
                (m+ALIGN-1)//ALIGN
            )*ALIGN

        self.rows=cursor

        # C3E validation geometry.
        assert self.tp==8
        assert T==64
        assert K==8
        assert self.local_i==256
        assert ALIGN==256
        assert max(ms)<=64
        assert min(ms)>0
        assert sum(ms)==512
        assert cursor==len(ms)*256

        self.c3e_ms=[int(x) for x in ms]

        self.c3e_groups=len(ms)

        # C3F1 fixed-shape validation metadata.

        prefixes=[]
        cursor_valid=0

        for m in self.c3e_ms:

            assert 0<m<=64

            prefixes.append(cursor_valid)

            cursor_valid+=m

        assert cursor_valid==512

        assert len(prefixes)==self.c3e_groups

        assert all(
            0<=off<512 and off+m<=512
            for off,m in zip(prefixes,self.c3e_ms)
        )

        self.c3f_meta=torch.tensor(
            [
                [off,0x43524631]
                for off in prefixes
            ],
            dtype=torch.int32,
            device=device
        )

        self.c3f_disabled=torch.zeros_like(
            self.c3f_meta
        )

        self.c3f_enabled=False

        print(
            "C3F1_ROUTE_PLAN",
            "GROUPS",self.c3e_groups,
            "MAX_M",max(self.c3e_ms),
            "SF_UNALIGNED_32",
            sum((off*2)%32!=0 for off in prefixes),
            flush=True
        )


        dc_slots=[]

        for group,m in enumerate(ms):
            dc_slots.extend(
                group*64+j
                for j in range(m)
            )

        assert len(dc_slots)==512

        self.c3e_slots=torch.tensor(
            dc_slots,
            dtype=torch.long,
            device=device
        )

        self.c3e_rw=torch.zeros(
            (len(ms),64),
            dtype=torch.float32,
            device=device
        )


        self.layout=torch.tensor(
            ends,
            dtype=torch.int32,
            device=device
        )

        self.valid=torch.tensor(
            valid,
            dtype=torch.long,
            device=device
        )

        # Fixed route plan. Rebuild on every route change before capture.
        mode = os.environ.get("DC_G6_COMBINE", "ref")
        if mode not in ("ref", "single"):
            raise ValueError(mode)
        self.combine_index = None
        if mode == "single":
            self.combine_index = torch.tensor(
                compose_rows(valid, inverse.tolist()), dtype=torch.long, device=device
            )

        active_npu=active.to(device)

        self.w1=tuple(
            x.index_select(
                0,active_npu
            ).contiguous()
            for x in weights[0]
        )

        self.w2=tuple(
            x.index_select(
                0,active_npu
            ).contiguous()
            for x in weights[1]
        )

        def buf(*shape,dtype):

            return torch.empty(
                shape,
                dtype=dtype,
                device=device
            )

        self.a1=buf(
            self.rows,H//2,
            dtype=torch.int8
        )

        self.s1=buf(
            self.rows,H//64,
            dtype=torch.int16
        )

        self.y1=buf(
            self.rows,2*self.local_i,
            dtype=torch.bfloat16
        )

        self.compact=(
            self.y1[160:228]
            .view(torch.uint8)
            .view(512,136)
        )

        assert self.compact.is_contiguous()

        assert self.compact.numel()==69632

        assert self.compact.data_ptr()==(
            self.y1.data_ptr()+160*1024
        )


        self.a2=buf(
            self.rows,I//2,
            dtype=torch.int8
        )

        self.s2=buf(
            self.rows,I//64,
            dtype=torch.int16
        )

        self.y2=buf(
            self.rows,self.local_h,
            dtype=torch.bfloat16
        )

        self.a1.zero_()
        self.a2.zero_()

        self.s1.fill_(0x7f7f)
        self.s2.fill_(0x7f7f)

        self.input_width=H//2+H//32

        self.mid_width=(
            self.local_i//2
            +self.local_i//32
        )

        self.input_recv=buf(
            T,self.input_width,
            dtype=torch.uint8
        )

        self.mid_recv=buf(
            self.tp*T*K,self.mid_width,
            dtype=torch.uint8
        )


        # G5-C1 FP4 compact direct-consume storage.
        # Enabled only with the corresponding device kernel.

        self.g5_direct=True
        self.g5_kernel_ready=True

        self.g5_payload_bytes=8*69632
        self.g5_prefix_offset=self.g5_payload_bytes

        self.g5_prefix_bytes=256*4

        assert self.a2.is_contiguous()

        assert self.a2.dtype==torch.int8

        assert self.a2.numel()>=(
            self.g5_payload_bytes+
            self.g5_prefix_bytes
        )

        self.g5_storage=(
            self.a2
            .view(torch.uint8)
            .reshape(-1)
        )

        self.g5_mid_recv=(
            self.g5_storage[
                :self.g5_payload_bytes
            ]
            .view(self.tp*T*K,self.mid_width)
        )

        self.g5_prefix=(
            self.g5_storage[
                self.g5_prefix_offset:
                self.g5_prefix_offset+
                self.g5_prefix_bytes
            ]
            .view(torch.int32)
        )

        assert self.g5_mid_recv.numel()==557056
        assert self.g5_prefix.numel()==256

        assert self.g5_prefix.data_ptr()==(
            self.a2.data_ptr()+557056
        )

        self.g5_prefix.zero_()

        self.g5_prefix[
            :self.c3e_groups
        ].copy_(
            self.c3f_meta[:,0]
        )

        self.recv=buf(
            T,self.local_h,
            dtype=torch.bfloat16
        )

        self.output=buf(
            self.local_t,H,
            dtype=torch.bfloat16
        )

        log(
            "PLAN_READY",
            self.seq,
            "TP",self.tp,
            "ACTIVE",self.groups,
            "ROWS",self.rows,
            "MAX_M",self.max_m
        )

    def grouped(self,a,s,w,y):

        FN(
            (a,s),
            w,
            y,
            self.layout,
            recipe=(1,1,32),
            use_psum_layout=True,
            expected_m_for_psum_layout=self.max_m
        )

    def forward(self,packed_x,global_probs):

        if self.g5_direct:
            assert self.g5_kernel_ready
            assert self.c3f_enabled
            assert self.tiled
            assert self.tp==8


        assert packed_x.shape==(
            self.local_t,
            self.input_width
        )

        assert global_probs.shape==(T,K)

        dist.all_gather_into_tensor(
            self.input_recv,
            packed_x
        )

        routed=self.input_recv.index_select(
            0,self.token_index
        )

        input_q=(
            routed[:,:H//2]
            .contiguous()
            .view(torch.int8)
        )

        input_s=(
            routed[:,H//2:]
            .contiguous()
            .view(torch.int16)
        )

        self.a1.index_copy_(
            0,self.valid,input_q
        )

        if getattr(self,"g3_byte",False):

            g3dst=self.s1
            g3src=input_s

            assert g3dst.dtype==torch.int16
            assert g3src.dtype==torch.int16

            assert g3dst.stride(-1)==1
            assert g3src.stride(-1)==1

            assert g3dst.ndim==2
            assert g3src.ndim==2

            assert g3dst.shape[1]==g3src.shape[1]

            g3dst.view(torch.int8).index_copy_(
                0,
                self.valid,
                g3src.view(torch.int8)
            )

        else:
            self.s1.index_copy_(
                0,self.valid,input_s
            )

        # Prepare route weights in expert-major order.
        dc_rw=(
            global_probs.reshape(-1)
            .index_select(0,self.order)
            .float()
            .contiguous()
        )

        self.c3e_rw.view(-1).index_copy_(
            0,
            self.c3e_slots,
            dc_rw
        )

        # Rows 128 and 129 are outside the valid BF16 area.
        dc_storage=self.y1.view(
            self.c3e_groups,
            256,
            512
        )

        dc_storage[:,128,:128].copy_(
            self.c3e_rw.view(torch.bfloat16)
        )

        fused=self.c3f_enabled

        if fused:
            assert self.tiled
            assert self.use_vf

        dc_meta=(
            self.c3f_meta if fused
            else self.c3f_disabled
        )

        dc_storage[:,130,:4].copy_(
            dc_meta.view(torch.bfloat16)
        )


        self.grouped(
            self.a1,self.s1,
            self.w1,self.y1
        )

        if not fused:
            z=self.y1.index_select(
                0,self.valid
            )

        if getattr(self,"tiled",False):
            r=T*K

            b=self.local_i//128

            assert b in (2,8)

            if fused:
                send=self.compact
            else:
                rw=(
                    global_probs.reshape(-1)
                    .index_select(0,self.order)
                    .reshape(r,1,1)
                )

                if self.use_vf and self.tp==2:
                    import dc_vf

                    assert (r,b,self.mid_width)==(512,8,544)

                    rw=rw.float().contiguous()

                    assert z.shape==(512,2048)
                    assert z.is_contiguous()
                    assert z.dtype==torch.bfloat16
                    assert rw.numel()==512
                    assert rw.dtype==torch.float32
                    assert z.device==rw.device

                    send=z.new_empty(
                        (512,544),
                        dtype=torch.uint8
                    )

                    dc_vf.run(
                        z.data_ptr(),
                        rw.data_ptr(),
                        send.data_ptr()
                    )

                else:
                    zt=z.reshape(
                        r,b,2,128
                    )

                    gate=zt[:,:,0,:]

                    up=zt[:,:,1,:]

                    act=swiglu(
                        gate,
                        up,
                        rw,
                        float("inf")
                    )

                    q,s=quant(
                        act.reshape(r*b,128)
                    )

                    assert q.shape==(r*b,64)

                    assert s.shape==(r*b,4)

                    qp=(
                        q.reshape(r,b,64)
                        .transpose(0,1)
                        .contiguous()
                    )

                    sp=(
                        s.reshape(r,b,2,2)
                        .permute(1,2,0,3)
                        .contiguous()
                    )

                    assert qp.shape==(b,r,64)

                    assert sp.shape==(b,2,r,2)

                    send=torch.cat(
                        (
                            qp.flatten(),
                            sp.flatten()
                        )
                    ).view(
                        r,self.mid_width
                    )

                    assert send.shape==(T*K,self.mid_width)

            if self.g5_direct:
                assert self.g5_kernel_ready
                assert self.c3f_enabled
                assert self.tp==8
                assert self.tiled
                assert r==512
                assert b==2

            recv_mid=(
                self.g5_mid_recv
                if self.g5_direct
                else self.mid_recv
            )

            dist.all_gather_into_tensor(
                recv_mid,
                send
            )

            mid=recv_mid.view(
                self.tp,-1
            )

            cut=b*r*64

            if not self.g5_direct:
                full_q=(
                    mid[:,:cut]
                    .reshape(self.tp,b,r,64)
                    .permute(2,0,1,3)
                    .contiguous()
                    .view(r,I//2)
                    .view(torch.int8)
                )

            full_s=(
                mid[:,cut:]
                .reshape(self.tp,b,2,r,2)
                .permute(3,0,1,2,4)
                .contiguous()
                .view(r,I//32)
                .view(torch.int16)
            )

            if not self.g5_direct:
                assert full_q.shape==(r,I//2)

            assert full_s.shape==(r,I//64)

        else:
            gate,up=z.chunk(2,dim=-1)

            rw=global_probs.reshape(-1).index_select(
                0,self.order
            ).reshape(-1,1)

            act=swiglu(
                gate,
                up,
                rw,
                float("inf")
            )

            q,s=quant(act)

            mid_send=torch.cat(
                [q,s],dim=1
            ).contiguous()

            dist.all_gather_into_tensor(
                self.mid_recv,
                mid_send
            )

            mid=self.mid_recv.view(
                self.tp,T*K,self.mid_width
            )

            split=self.local_i//2

            full_q=(
                mid[:,:,:split]
                .transpose(0,1)
                .contiguous()
                .view(T*K,I//2)
                .view(torch.int8)
            )

            full_s=(
                mid[:,:,split:]
                .transpose(0,1)
                .contiguous()
                .view(T*K,I//32)
                .view(torch.int16)
            )


        if not self.g5_direct:

            self.a2.index_copy_(
                0,self.valid,full_q
            )

        if getattr(self,"g3_byte",False):

            g3dst=self.s2
            g3src=full_s

            assert g3dst.dtype==torch.int16
            assert g3src.dtype==torch.int16

            assert g3dst.stride(-1)==1
            assert g3src.stride(-1)==1

            assert g3dst.ndim==2
            assert g3src.ndim==2

            assert g3dst.shape[1]==g3src.shape[1]

            g3dst.view(torch.int8).index_copy_(
                0,
                self.valid,
                g3src.view(torch.int8)
            )

        else:
            self.s2.index_copy_(
                0,self.valid,full_s
            )

        self.grouped(
            self.a2,self.s2,
            self.w2,self.y2
        )

        restored = restore(
            self.y2, self.valid, self.inverse, self.combine_index
        )

        send=(
            restored
            .reshape(T,K,self.local_h)
            .float()
            .sum(dim=1)
            .bfloat16()
            .contiguous()
        )

        dist.all_to_all_single(
            self.recv,
            send
        )

        self.output.view(
            self.local_t,
            self.tp,
            self.local_h
        ).copy_(
            self.recv.view(
                self.tp,
                self.local_t,
                self.local_h
            ).transpose(0,1)
        )

        return self.output
