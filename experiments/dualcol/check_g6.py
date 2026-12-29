"""Run without dependencies, or pass --npu on one reserved healthy device."""
import argparse
import json
from pathlib import Path
from collections import Counter
from g6_combine import compose_rows, restore


class Rows(list):
    def index_select(self, dim, idx):
        assert dim == 0
        return Rows(self[i] for i in idx)


def check_device(valid, inverse, combined, size):
    v, inv, idx = [torch.tensor(x, dtype=torch.long, device='npu') for x in
                   (valid, inverse, combined)]
    y = torch.full((size, 768), float('nan'), dtype=torch.bfloat16, device='npu')
    def feed(x):
        y.index_copy_(0, v, x)
    def combine(j):
        z = restore(y, v, inv, j)
        return z, z.reshape(64, 8, 768).float().sum(dim=1).bfloat16().contiguous()
    a, b = [torch.randn(512, 768).bfloat16().to('npu') for _ in range(2)]
    feed(a)
    stream = torch.npu.Stream()
    torch.npu.synchronize()
    with torch.npu.stream(stream):
        for _ in range(3):
            combine(idx)
        stream.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream):
            captured = combine(idx)
    torch.npu.synchronize()
    first = None
    for step, x in enumerate((a, b, a)):
        feed(x)
        ref = combine(None)
        eager = combine(idx)
        for dst in captured:
            dst.fill_(float('nan'))
        torch.npu.synchronize()
        graph.replay()
        torch.npu.synchronize()
        for gold, opt, replay in zip(ref, eager, captured):
            cpu = gold.cpu()
            assert torch.isfinite(cpu).all()
            for got in (opt, replay):
                assert torch.equal(cpu.view(torch.int16), got.cpu().view(torch.int16))
        out = captured[1].cpu()
        if step == 0:
            first = out
        else:
            assert torch.equal(first, out) == (step == 2)


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('Disable Python -O')
    parser = argparse.ArgumentParser()
    parser.add_argument('--npu', action='store_true')
    args = parser.parse_args()
    if args.npu:
        import torch
        import torch_npu
        torch.npu.set_device(0)
        torch.manual_seed(616)
    plans = json.loads(Path(__file__).with_name('routes.json').read_text())
    assert sorted(p['seq'] for p in plans) == list(range(3, 32))
    total = 0
    for p in plans:
        ids = p['original_ids']
        assert len(ids) == 64 and all(len(set(x)) == len(x) == 8 for x in ids)
        flat = sum(ids, [])
        h = Counter(flat)
        assert 0 <= min(h) <= max(h) < 256
        assert [h[i] for i in range(256)] == p['hist256']
        order = sorted(range(512), key=flat.__getitem__)
        inverse = sorted(range(512), key=order.__getitem__)
        groups = sorted(h)
        valid = [256*g+i for g,e in enumerate(groups) for i in range(h[e])]
        combined = compose_rows(valid, inverse)
        # Independent physical slots from per-expert arrival counters.
        seen = Counter()
        expected = []
        for e in flat:
            expected.append(groups.index(e)*256 + seen[e])
            seen[e] += 1
        assert combined == expected and sorted(combined) == valid
        size = 256*len(groups)
        y = Rows(range(size))
        assert restore(y, valid, inverse, None) == restore(y, valid, inverse, combined) == expected
        if args.npu:
            check_device(valid, inverse, combined, size)
            print('EXACT_EAGER_GRAPH_ABA', p['seq'], flush=True)
        total += len(flat)
    print('G6_B1_NPU_PASS' if args.npu else 'G6_B1_CPU_PASS', len(plans), total)
