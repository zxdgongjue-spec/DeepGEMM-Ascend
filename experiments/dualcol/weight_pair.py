def weight_pair(w, sf):
    import torch

    if w.dtype not in (torch.int8, torch.uint8):
        raise TypeError(f"Invalid FP4 weight dtype: {w.dtype}")

    if sf.dtype != torch.uint8:
        raise TypeError(f"Invalid FP4 scale dtype: {sf.dtype}")

    if (
        w.ndim != 3
        or w.shape[-1] % 32
        or sf.shape != (*w.shape[:2], w.shape[-1] // 32, 2)
    ):
        raise ValueError(
            f"Unexpected MX shapes: {w.shape}, {sf.shape}"
        )

    packed_w = w.contiguous().view(torch.int8)
    packed_sf = sf.contiguous().view(torch.int16).squeeze(-1)

    return packed_w, packed_sf
