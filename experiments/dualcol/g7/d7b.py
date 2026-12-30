"""G7 D7B isolated compact SF device probe. Never install this private header."""
import os,sys,shutil,subprocess,re,time,difflib
from pathlib import Path

def stage(base):
    shutil.copytree(base/'tp8','probe')
    os.chdir('probe')
    for f in ('local_dc.py','local_test.py'):
        shutil.copy2(base/'frozen'/f,f)
    h=Path('N/deep_gemm/include/deep_gemm/fp8_gemm.hpp')
    p=Path('local_dc.py')
    t=Path('local_test.py')
    originals={x:x.read_text() for x in (h,p,t)}
    s=originals[h]
    assert s.startswith('#define DC_ROW_SFA_V1 1') and 'gm_a.addr + G5_PREFIX_BYTES' in s
    anchor='                    if constexpr (dcTiles == 2 || dcTiles == 3) {'
    i=s.rindex(anchor,0,s.index('const gm_ptr<int16_t, Major::K> row_sf'))
    assert 'asc_sync_wait' in s[i-180:i] and 'row_sf' in s[i:i+350]
    h.write_text(s[:i]+"""                    if constexpr (dcTiles == 3) {
                        static_assert(SHAPE_N == 768 && SHAPE_K == 2048 &&
                                      BLOCK_M == 256 && BLOCK_K == 512 &&
                                      kSFPairsPerChunk == 32 && kSFKBlocks == 4);
                        // D7B: compact [rank][4 SF pairs][512 routes].
                        const uint32_t group7 = scheduler.get_group_idx();
                        const auto prefix7 = reinterpret_cast<__gm__ int32_t*>(gm_a.addr + 557056u);
                        const uint32_t start7 = static_cast<uint32_t>(prefix7[group7]);
                        const uint32_t rows7 = static_cast<uint32_t>(grouped_layout[group7]) - group7 * 256u;
                        const gm_ptr<int16_t, Major::MN> compact7(
                            512, gm_a.addr + 65536u + start7 * 2u, 34816u);
                        copy_gm_to_l1_mx(l1_sfa[l1_sfa_stage_idx], compact7,
                            rows7, 4, kL2CtrlA, 8, 4, 69632);
                    } else if constexpr (dcTiles == 2) {"""+s[i+len(anchor):])
    s=originals[p]
    a=s.index('        recv_mid=self.g5_mid_recv',s.index('    def second('))
    b=s.index('        self.grouped(',a)
    assert 'self.s2' in s[a:b] and 'full_s' in s[a:b] and 'self.a2,self.s2' in s[b:b+100]
    p.write_text(s[:a]+"""        # D7B: s2 remains poisoned, retained only for the host ABI.
        assert self.g5_mid_recv.data_ptr()==self.a2.data_ptr()
        assert self.g5_prefix.data_ptr()==self.a2.data_ptr()+557056
"""+s[b:])
    s=originals[t]
    assert 'd.s2.fill_(0x7f7f)' in s and 'dc_row_v1.prepare' in s
    if 'G7_DIGEST' not in s:
        mark="        gold=snapshot(body('ref'))"
        assert s.count(mark)==1
        s=s.replace(mark,mark+"""
        import hashlib
        digest=hashlib.sha256()
        for tensor in gold:
            digest.update(tensor.contiguous().view(torch.uint8).numpy().tobytes())
        print('G7_DIGEST',seq,step,digest.hexdigest())""")
    t.write_text(s)
    for x in (p,t): compile(x.read_text(),str(x),'exec')
    Path('../d7b.diff').write_text(''.join(''.join(difflib.unified_diff(v.splitlines(True),k.read_text().splitlines(True),str(k),str(k))) for k,v in originals.items()))
    print('D7B_STAGE_PASS',flush=True)

def main(base,model,dev):
    assert dev in list('01234567') and (model/'quant_model_weights.safetensors.index.json').is_file()
    subprocess.run(['sha256sum','--quiet','-c','source.sha256'],cwd=base,check=True)
    gold=(base/'frozen/digests.txt').read_text().splitlines()
    assert len(gold)==87
    stage(base)
    for x in ('jit','cache','tmp'): Path(x).mkdir()
    n=str(Path('N').resolve())
    env=dict(os.environ,MODEL=str(model),DG_NATIVE_FP4_ROOT=n,PYTHONPATH=n+os.pathsep+os.getenv('PYTHONPATH',''),
             ASCEND_RT_VISIBLE_DEVICES=dev,DG_JIT_CACHE_DIR=str(Path('jit').resolve()),
             XDG_CACHE_HOME=str(Path('cache').resolve()),TMPDIR=str(Path('tmp').resolve()),
             D1_ALL='1',D3_PERF='0',DC_G6_COMBINE='ref',OMP_NUM_THREADS='4',PYTHONDONTWRITEBYTECODE='1')
    stable=0
    for _ in range(180):
        raw=subprocess.check_output(['npu-smi','info'],text=True,timeout=30)
        lines=raw.splitlines()
        ok=False
        for j,line in enumerate(lines[:-1]):
            if not re.search(rf'\|\s*{dev}\s*\|\s*Ascend950DT\s*\|\s*OK\s*\|',line): continue
            mem=re.findall(r'(\d+)\s*/\s*(\d+)',lines[j+1])
            ok=bool(mem and int(mem[-1][0])<10000 and re.search(rf'No running processes found in NPU\s+{dev}\b',raw))
        stable=stable+1 if ok else 0
        print('DEVICE',dev,'STABLE',stable,flush=True)
        if stable==2: break
        time.sleep(10)
    else: raise RuntimeError('NO_FREE_DEVICE')
    got=[]
    with open('bench.log','x') as f, subprocess.Popen([sys.executable,'-u','local_test.py'],env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True) as proc:
        for line in proc.stdout:
            f.write(line)
            print(line,end='',flush=True)
            if line.startswith('G7_DIGEST '): got.append(line.strip())
        assert proc.wait()==0,proc.returncode
    assert got==gold,'D7B_CROSS_DIGEST_MISMATCH'
    lines=Path('bench.log').read_text().splitlines()
    assert {x for x in lines if x.startswith('LOCAL_EXACT ')}=={f'LOCAL_EXACT {q} {i} {a}' for q in range(3,32) for i in range(3) for a in ('ref','opt1','opt2')}
    print('G7_D7B_EXACT_PASS 87 DIGESTS 261 GRAPH_CHECKS')

if __name__=='__main__':
    if not __debug__: raise RuntimeError('assertions required')
    main(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve(),sys.argv[3])
