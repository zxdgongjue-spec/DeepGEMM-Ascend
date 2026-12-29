"""G7-C1-B isolated local ABBA. Both arms use G7-B. Only OPT uses K64 NZ B for GMM1.
Usage: python3 nz_g1.py RESULTS B2 C2 MODEL DEVICE, under Native32.
"""
import hashlib, json, math, os, shutil, statistics as st, subprocess, sys, tempfile
from pathlib import Path
from direct import patch, edit

def nz_kernel(f):
    old='if (!reuse_b) copy_gm_to_l1(l1b[l1b_stage_idx], b.index(0, k_idx), actual_n, actual_k, kL2CtrlB);'
    return edit(f,old,"""if constexpr (dcTiles == 2) {
                    static_assert(BLOCK_K == 512 && SHAPE_K == 6144);
                    // b already points to the expert and N tile. Each K64 stripe
                    // stores 256 consecutive 32-byte rows. Eight stripes per load.
                    auto nz_b = b;
                    nz_b.addr += k_idx * (BLOCK_N / 2);
                    copy_gm_to_l1<true>(l1b[l1b_stage_idx], nz_b, BLOCK_N, BLOCK_K,
                                        kL2CtrlB, 1, BLOCK_N);
                } else {
                    """+old+"""
                }""")

def nz_test(t):
    anchor='        d.w1,d.w2=m.pack(d.w1,True),m.pack(d.w2,False)'
    return edit(t,anchor,anchor+"""
        # CPU packing outside capture. Keep the original SF stride and exponents.
        w,sf=d.w1
        assert w.dtype==torch.int8 and w.shape==(d.groups,512,3072)
        cpu=w.cpu().contiguous()
        nz=cpu.reshape(d.groups,2,256,96,32).transpose(2,3).contiguous()
        assert torch.equal(nz.transpose(2,3).reshape_as(cpu),cpu)
        d.w1=(nz.view_as(cpu).to(dev),sf)
        del cpu,nz,w
""")

def run():
    if not __debug__: raise RuntimeError('Enable assertions')
    results,b,c,model,dev=sys.argv[1:]
    assert dev in list('01234567')
    src=Path(__file__).resolve().parents[1]
    sc=Path(os.environ['DG_NATIVE_FP4_ROOT'])/'deep_gemm/include/deep_gemm/scheduler.hpp'
    fp=src/'fp8_gemm.hpp'
    assert hashlib.sha256(sc.read_bytes()).hexdigest()=='641703344aff7b29e6beda6f949976fd45473b38ef77c88329248b22ed218391'
    assert hashlib.sha256(fp.read_bytes()).hexdigest()=='2f31ca22f9675770645334e6b8b035baae66038ef266fa43e0e571d783c67332'
    copy_header=sc.parent/'ascend/copy.hpp'
    assert 'const uint32_t page_size = dst_batch_stride_blocks;' in copy_header.read_text()
    print('COPY_SHA',hashlib.sha256(copy_header.read_bytes()).hexdigest())
    s,f=patch(sc.read_text(),fp.read_text())
    out=Path(tempfile.mkdtemp(prefix='DC4-G7-C1-B.',dir=results)).resolve()
    print('G7_OUTPUT=',out,flush=True)
    data=[]
    for label in ('REF_A','OPT_A','OPT_B','REF_B'):
        print('BEGIN',label,flush=True)
        d=out/label
        shutil.copytree(src,d)
        (d/'scheduler.hpp').write_text(s)
        opt_arm=label.startswith('OPT')
        (d/'fp8_gemm.hpp').write_text(nz_kernel(f) if opt_arm else f)
        sh=d/'d1/run.sh'
        sh.write_text(sh.read_text().replace('fp8_gemm.hpp,epilogue.hpp','fp8_gemm.hpp,epilogue.hpp,scheduler.hpp').replace('fp8_gemm,epilogue}', 'fp8_gemm,epilogue,scheduler}'))
        test=d/'d1/local_test.py'
        if opt_arm:
            test.write_text(nz_test(test.read_text()))
        test.write_text(edit(test.read_text(),'        gold=snapshot(body(\'ref\'))',"""        gold=snapshot(body('ref'))
        import hashlib
        digest=hashlib.sha256()
        for tensor in gold:
            digest.update(tensor.contiguous().view(torch.uint8).numpy().tobytes())
        print('G7_DIGEST',seq,step,digest.hexdigest())"""))
        env=dict(os.environ,D1_LOCAL_DEV=dev,D3_PERF='1',D1_ALL='1',D1_PREP_ONLY='0')
        subprocess.run(['bash',str(sh),str(d),b,c,model],env=env,check=True)
        folder,=d.glob('DC4-G6-D1.*')
        log=(folder/'bench.log').read_text().splitlines()
        hashes=[x for x in log if x.startswith('G7_DIGEST ')]
        assert len(hashes)==87 and sum(x.startswith('LOCAL_EXACT ') for x in log)==261
        if not data: reference=hashes
        assert hashes==reference,label
        print('CROSS_EXACT',label,flush=True)
        data.append([json.loads((folder/f'd3_s{i}.json').read_text()) for i in range(3,32)])
    for metric in ('event','wall'):
        for arm in ('g1','g2','pair','opt2'):
            def med(row):
                vals=row[metric][arm]
                assert len(vals)==36 and all(math.isfinite(v) and v>0 for v in vals)
                return st.median(vals)
            a,b1,b2,z=[[med(row) for row in run] for run in data]
            base=(st.mean(a)+st.mean(z))/2
            opt=(st.mean(b1)+st.mean(b2))/2
            print('G7_US',metric,arm,'REF',round(base,3),'OPT',round(opt,3),
                  'SAVE_AB',round(st.mean(a)-st.mean(b1),3),'SAVE_BA',round(st.mean(z)-st.mean(b2),3),
                  'REF_DRIFT',round(st.mean(z)-st.mean(a),3),'PCT',round(100*(1-opt/base),3),
                  'BOTH_WIN',sum(x>y and u>v for x,y,v,u in zip(a,b1,b2,z)),'/29')
    print('G7_C1B_ABBA_COMPLETE')

if __name__=='__main__': run()
