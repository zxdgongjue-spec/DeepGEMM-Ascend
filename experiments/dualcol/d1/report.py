import json, math, os, statistics as st
from pathlib import Path
arms=['ep','ref','opt1','opt2']
for metric in ['event','wall']:
    totals=dict.fromkeys(arms,0.)
    for seq in (range(3,32) if os.getenv('D1_ALL')=='1' else [16,9,5]):
        rows=[json.loads(Path(f's{seq}_r{i}.json').read_text())[metric] for i in range(8)]
        assert all(len(row[k])==32 and all(math.isfinite(v) and v>0 for v in row[k])
                   for row in rows for k in arms)
        values={k:list(map(max,zip(*(row[k] for row in rows)))) for k in arms}
        med={k:st.median(v) for k,v in values.items()}
        for k in arms:
            totals[k]+=med[k]
        print('D1_US',metric,seq,{k:round(v,3) for k,v in med.items()})
        for k in arms[:-1]:
            delta=[a-b for a,b in zip(values[k],values['opt2'])]
            print('PAIRED',metric,seq,k,'minus opt2',round(st.median(delta),3),'WIN',sum(x>0 for x in delta),'/32')
    for k in arms[:-1]:
        print('AGGREGATE',metric,k,'vs opt2 REDUCTION_PCT',round(100*(1-totals['opt2']/totals[k]),3))
print('D1_ANALYSIS_PASS')
