"""G7-C1-A CPU audit. Default synthetic, optional real layer 3 via --model DIR."""
import argparse
import json
from pathlib import Path
import numpy as np

def pack_k64(w):
    # Already in DualCol Gate/Up order. Preserve the external tensor shape.
    n, b = w.shape
    assert n % 256 == b % 32 == 0 and w.dtype == np.uint8
    return w.reshape(-1,256,b//32,32).swapaxes(1,2).copy().reshape(n,b)

def audit(w,s,stage):
    n,b=w.shape
    assert (n,b)==((4096,3072) if stage==1 else (6144,1024))
    assert s.shape==(n,b//16) and s.dtype==np.uint8
    # Reference full EP expert interleaved first, then cut by TP rank.
    def native(x):
        if stage==1:
            gate,up=np.split(x,2)
            x=np.stack([a.reshape(-1,128,x.shape[-1]) for a in (gate,up)],axis=1)
        return x.reshape(-1,256,x.shape[-1])
    ref=native(w).reshape(-1,256,b//32,32).transpose(0,2,1,3).copy()
    sf=native(s).reshape(-1,256,b//32,2).transpose(0,2,1,3).copy()
    tiles=n//8//256
    count=0
    for rank in range(8):
        def local(x):
            if stage==1:
                rows=np.concatenate([np.split(h,8)[rank] for h in np.split(x,2)])
                return rows.reshape(2,tiles,128,-1).transpose(1,0,2,3).reshape(tiles*256,-1)
            return np.split(x,8)[rank]
        original=local(w)
        packed=pack_k64(original).reshape(-1)
        scales=local(s).copy().view(np.uint16).T.copy()
        for t in range(tiles):
            g=rank*tiles+t
            sl=slice(t*256,(t+1)*256)
            assert np.array_equal(scales[:,sl],sf[g].view(np.uint16).squeeze(-1))
            for k in range(0,b*2,512):
                off=t*256*b+k*256//2
                assert off==count%(tiles*b*256)
                block=packed[off:off+65536].reshape(8,256,32)
                assert np.array_equal(block,ref[g,k//64:k//64+8])
                assert np.array_equal(block.transpose(1,0,2).reshape(256,256),
                                      original[sl,k//2:k//2+256])
                count+=65536
    assert count==w.size
    return count,s.size

def main():
    if not __debug__: raise RuntimeError('Assertions required')
    parser=argparse.ArgumentParser()
    parser.add_argument('--model',type=Path)
    model=parser.parse_args().model
    rng=np.random.default_rng(950)
    if model:
        from safetensors import safe_open
        wm=json.loads((model/'quant_model_weights.safetensors.index.json').read_text())['weight_map']
    total=[0,0]
    for e in range(256 if model else 1):
        for stage,n,b in [(1,4096,3072),(2,6144,1024)]:
            def tensor(suffix,width):
                if not model:
                    return rng.integers(0,256,(n,width),dtype=np.uint8)
                parts=[]
                for proj in (['gate','up'] if stage==1 else ['down']):
                    key=f'model.layers.3.mlp.experts.{e}.{proj}_proj.{suffix}'
                    with safe_open(str(model/wm[key]),framework='pt',device='cpu') as f:
                        parts.append(f.get_tensor(key).numpy().copy())
                return np.concatenate(parts)
            sizes=audit(tensor('weight',b),tensor('weight_scale',b//16),stage)
            total=[a+b0 for a,b0 in zip(total,sizes)]
        if (e+1)%32==0: print('EXPERTS_PASS',e+1,flush=True)
    print('G7_C1A_LAYOUT_PASS','REAL' if model else 'SYNTHETIC','W_BYTES',total[0],'SF_BYTES',total[1])

if __name__=='__main__': main()
