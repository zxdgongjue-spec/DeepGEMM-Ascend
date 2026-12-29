"""Summarize the benchmark log without importing torch or running the device."""
import statistics as st
import math
from pathlib import Path
import sys

def read(path):
    lines=Path(path).read_text().splitlines()
    exact=sorted(int(l.split()[1]) for l in lines if l.startswith('B2_EXACT '))
    if exact!=list(range(3,32)) or 'G6_B2_EXACT_PASS' not in lines:
        raise ValueError('Incomplete correctness run')
    data=[]
    for l in lines:
        if l.startswith('B2_US REF SINGLE NATIVE '):
            seq,a,b,c=l.split()[4:]
            data.append((int(seq),float(a),float(b),float(c)))
    if sorted(x[0] for x in data)!=[5,9,16,19,24,27] or not all(
        math.isfinite(x) and x>0 for row in data for x in row[1:]):
        raise ValueError('Invalid timing data')
    return data

for path in sys.argv[1:]:
    data=read(path)
    a,b,c=[st.mean(t) for t in list(zip(*data))[1:]]
    print(path,'REF SINGLE NATIVE',round(a,4),round(b,4),round(c,4),
          'SAVE_US',round(a-c,4),'EXTRA_VS_SINGLE',round(b-c,4),
          'REDUCTION_PCT',round(100*(1-c/a),3),'SPEEDUP',round(a/c,4),
          'WIN',sum(x[1]>x[3] for x in data),'/6')
    print('G6_B2_ANALYSIS_PASS')
