import torch
import torch_npu

def bf(x):

    return x.to(torch.bfloat16).float()

def swiglu(gate, up, route, clamp):

    gate = gate.float()
    up = up.float()

    gate = torch.clamp(gate, max=clamp)

    up = torch.clamp(
        up,
        min=-clamp,
        max=clamp,
    )

    y = gate / (1.0 + torch.exp(-gate))

    y = y * up

    y = y * route

    return y.to(torch.bfloat16).contiguous()

def quant(x):

    assert x.dtype == torch.bfloat16

    q, sf = torch_npu.npu_dynamic_mx_quant(
        x.contiguous(),
        dst_type=torch_npu.float4_e2m1fn_x2,
        round_mode="round",
    )

    q = (
        q.contiguous()
        .view(torch.uint8)
        .reshape(x.shape[0], -1)
    )

    sf = (
        sf.contiguous()
        .view(torch.uint8)
        .reshape(x.shape[0], -1)
    )

    assert q.shape == (
        x.shape[0],
        x.shape[1] // 2,
    ), (q.shape, x.shape)

    assert sf.shape == (
        x.shape[0],
        x.shape[1] // 32,
    ), (sf.shape, x.shape)

    return q, sf

