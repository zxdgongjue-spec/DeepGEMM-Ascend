"""B1-R0 offline triage. Run in a fresh directory with the failed B1 root.
No device calls. Current memory counters are context only. A PASS means evidence
was collected, never that the failure was fixed. Preserve missing-log markers.
"""
import sys,re,subprocess,datetime
from pathlib import Path
p=Path(sys.argv[1]).resolve()
run=p/'DIRECT/run'
log=(p/'controller.log').read_text(errors='replace')
assert 'BEGIN DIRECT' in log and (p/'exit_code.txt').read_text().strip()=='1'
tail=log.split('BEGIN DIRECT')[-1]
assert re.search(r'exitcode:\s*-9.*215978',tail)
print('DIRECT_PLAN_RANKS',sorted(set(re.findall(r'RANK (\d+)\].*PLAN_READY 3\b',tail))))
print('DIRECT_EXACT',len(re.findall('G7_TP8_EXACT',tail)))
for line in tail.splitlines():
    if re.search('signal|kill|oom|error|exception|failed|warn.*sending|timeout|memory|fault',line,re.I):
        print('LOG',line[:350])
for f in ['d5_rank.py','b1_input.py']:
    for i,line in enumerate((run/f).read_text().splitlines(),1):
        if re.search(r'b1_input|SymmBuffer|prepare\(|\.graph\(|\.replay\(|\.barrier\(|\.synchronize\(|PLAN_READY|spec_from_file',line):
            print(f,i,line.strip())
for r in range(8):
    d=run/'jit'/str(r)
    files=[f for f in d.rglob('*') if f.is_file()]
    hits=[f for f in files if f.suffix=='.asc' and b'131072u+epoch' in f.read_bytes()]
    print('RANK',r,'FILES',len(files),'DIRECT_ASC',len(hits),'EPOCH_FILE',(run/f'epochs{r}.txt').exists())
    for f in hits[:1]:
        print('CACHE',f.relative_to(run),sorted(x.name for x in f.parent.iterdir())[:15])
print('NOW',datetime.datetime.now().astimezone().isoformat())
print('CURRENT_CGROUP',Path('/proc/self/cgroup').read_text().strip())
dirs=[Path('/sys/fs/cgroup'),Path('/sys/fs/cgroup/memory')]
for line in Path('/proc/self/cgroup').read_text().splitlines():
    _,controllers,name=line.split(':',2)
    if '..' not in Path(name).parts and (not controllers or 'memory' in controllers.split(',')):
        dirs.append(dirs[int(bool(controllers))]/name.lstrip('/'))
for d in dict.fromkeys(dirs):
    for name in ('memory.events','memory.events.local','memory.current','memory.max','memory.peak','memory.failcnt','memory.oom_control','memory.limit_in_bytes'):
        f=d/name
        if f.is_file():
            try: print('CURRENT',f,f.read_text().strip().replace('\n',' '))
            except OSError as e: print('UNAVAILABLE',e)
for cmd in (['journalctl','-k','--no-pager','--since','2026-12-31 09:35:00','--until','2026-12-31 09:40:00'],['dmesg','-T']):
    try:
        res=subprocess.run(cmd,capture_output=True,text=True,errors='replace',timeout=20)
        rows=[l for l in res.stdout.splitlines() if re.search(r'\b215978\b|oom.kill|out of memory|killed process|memory cgroup out',l,re.I)]
        focus=[l for l in rows if '215978' in l]
        print('KERNEL',cmd[0],'RC',res.returncode,'MATCHES',len(rows),'PID_LINES',len(focus),res.stderr[:180])
        for l in dict.fromkeys(focus[-6:]+rows[-6:]): print(l[:500])
    except (OSError,subprocess.TimeoutExpired) as e: print('UNAVAILABLE',e)
print('G8_B1_R0_COLLECTION_PASS')
