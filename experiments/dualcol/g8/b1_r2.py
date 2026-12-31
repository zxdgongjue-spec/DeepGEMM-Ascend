"""B1-R2 full A/B with R1W2 health checks. No device changes."""
import sys,runpy
from pathlib import Path
import d5,wait_b1w2
root=Path.cwd()
def ready(_):
    return wait_b1w2.inspect(0)
d5.ready=ready
runpy.run_path(str(root/'b1_input_tp8.py'),run_name='__main__')
p=root/'DIRECT/run'
for i in range(8):
    rows=[tuple(map(int,l.split())) for l in (p/f'epochs{i}.txt').read_text().splitlines()]
    assert rows==[(seq,409) for seq in range(3,32)],(i,rows)
print('B1_R2_EPOCH_PASS 8 29 409')
