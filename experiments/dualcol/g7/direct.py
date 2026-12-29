"""G7-B. Run from an exported dualCol tree after activating Native32.
python3 experiments/dualcol/g7/direct.py RESULTS B2 C2 MODEL DEVICE
Only the local D3 harness may use the one-block-per-active-expert contract.
"""
import hashlib, json, math, os, shutil, statistics as st, subprocess, sys, tempfile
from pathlib import Path

def edit(s,old,new):
    if s.count(old)!=1:
        raise ValueError(old)
    return s.replace(old,new)

def patch(s,f):
    s=edit(s,'bool kSnake = true','bool kSnake = true, uint32_t dcTiles = 0')
    s=edit(s,'            update_m_group();\n        } else if constexpr',
             '            if constexpr (!dcTiles) update_m_group();\n        } else if constexpr')
    s=edit(s,'            while (true) {\n                if (block_idx < (current_m_block_cumsum',
"""            if constexpr (dcTiles != 0) {
                static_assert(BLOCK_M == 256 && BLOCK_N == 256 && kNumCores == 32);
                static_assert(dcTiles == 2 || dcTiles == 3);
                if (block_idx >= num_groups * dcTiles) return false;
                current_group_idx = block_idx / dcTiles;
                m_block_idx = current_group_idx;
                n_block_idx = block_idx % dcTiles;
                last_psum_m = current_group_idx * BLOCK_M;
                current_psum_m = static_cast<uint32_t>(grouped_layout[current_group_idx]);
                return true;
            }
            while (true) {
                if (block_idx < (current_m_block_cumsum""")
    for fn,line in [('get_global_m_idx','last_psum_m'),('get_actual_m','current_psum_m - last_psum_m'),
                    ('get_num_padding_rows','BLOCK_M - (current_psum_m - last_psum_m)')]:
        sig=fn+'(uint32_t m_block_idx) const {'
        s=edit(s,sig,sig+'\n        if constexpr (dcTiles != 0) return '+line+';')
    f=edit(f,'    Scheduler<kGemmType, BLOCK_M, BLOCK_N, kNumCores, kAlignment> scheduler(',
"""    constexpr uint32_t dcTiles =
        kGemmType == GemmType::MGroupedContiguousWithPsumLayout &&
        kMajorA == Major::K && kMajorB == Major::K && is_fp4<ab_dtype_t>() &&
        !kWithAccumulation && !kDirectStore && std::is_same_v<cd_dtype_t, bfloat16_t> &&
        BLOCK_M == 256 && BLOCK_N == 256 && kNumCores == 32 &&
        ((SHAPE_N == 512 && SHAPE_K == 6144) || (SHAPE_N == 768 && SHAPE_K == 2048))
        ? SHAPE_N / 256 : 0;
    Scheduler<kGemmType, BLOCK_M, BLOCK_N, kNumCores, kAlignment, 4, true, true, dcTiles> scheduler(""")
    return s,f

def run():
    if not __debug__: raise RuntimeError('Enable assertions')
    results,b,c,model,dev=sys.argv[1:]
    assert dev in list('01234567')
    src=Path(__file__).resolve().parents[1]
    sc=Path(os.environ['DG_NATIVE_FP4_ROOT'])/'deep_gemm/include/deep_gemm/scheduler.hpp'
    fp=src/'fp8_gemm.hpp'
    assert hashlib.sha256(sc.read_bytes()).hexdigest()=='641703344aff7b29e6beda6f949976fd45473b38ef77c88329248b22ed218391'
    assert hashlib.sha256(fp.read_bytes()).hexdigest()=='2f31ca22f9675770645334e6b8b035baae66038ef266fa43e0e571d783c67332'
    s,f=patch(sc.read_text(),fp.read_text())
    out=Path(tempfile.mkdtemp(prefix='DC4-G7-B.',dir=results)).resolve()
    print('G7_OUTPUT=',out,flush=True)
    data=[]
    for label in ('REF_A','OPT_A','OPT_B','REF_B'):
        print('BEGIN',label,flush=True)
        d=out/label
        shutil.copytree(src,d)
        (d/'scheduler.hpp').write_text(s if label.startswith('OPT') else sc.read_text())
        if label.startswith('OPT'): (d/'fp8_gemm.hpp').write_text(f)
        sh=d/'d1/run.sh'
        sh.write_text(sh.read_text().replace('fp8_gemm.hpp,epilogue.hpp','fp8_gemm.hpp,epilogue.hpp,scheduler.hpp').replace('fp8_gemm,epilogue}', 'fp8_gemm,epilogue,scheduler}'))
        test=d/'d1/local_test.py'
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
    print('G7_B_ABBA_COMPLETE')

if __name__=='__main__': run()
