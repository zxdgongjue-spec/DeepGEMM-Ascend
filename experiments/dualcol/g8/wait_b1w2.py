"""B1-R1W2. Keep the R1W allowlist. A new warning resets readiness."""
import re,time,subprocess
from pathlib import Path

def query(*args):
    return subprocess.check_output(['npu-smi','info',*args],text=True,timeout=30)

def inspect(attempt):
    raw=query()
    Path('devices.log').write_text(raw)
    cards=re.findall(r'\|\s*([0-7])\s*\|\s*Ascend950DT\s*\|\s*(\w+)\s*\|[^\n]*\n([^\n]+)',raw)
    if sorted(i for i,_,_ in cards)!=list('01234567'):
        raise RuntimeError('BAD_DEVICE_TABLE')
    ready=[]
    for i,status,row in cards:
        if status not in ('OK','Warning'):
            raise RuntimeError(('STOP_HEALTH',i,status))
        if status=='Warning':
            h=query('-t','health','-i',i)
            with open('health'+i+'.log','a') as f:
                print(time.ctime(),attempt,h,file=f)
            state=re.search(r'Health Status\s*:\s*(\w+)',h)
            if not state or state[1] not in ('OK','Warning'):
                raise RuntimeError(('STOP_DETAIL',i,h))
            match=re.search(r'Error Code[ \t]*:[ \t]*([^\r\n]+)',h)
            codes=set(match[1].upper().split()) if match else set()
            if state[1]!='Warning' or not codes or not codes<=allowed.get(int(i),set()):
                print('WAIT_WARNING',i,sorted(codes-allowed.get(int(i),set())),flush=True)
                continue
        mem=re.findall(r'(\d+)\s*/\s*(\d+)',row)
        if mem and int(mem[-1][0])<10000 and int(mem[-1][1])>=90000 and re.search(fr'No running processes found in NPU\s+{i}\b',raw):
            ready.append(int(i))
    return sorted(ready)

allowed={1:{'81AF8009'},3:{'81AF8009'},5:set('8F184C11 8F184C12 8F184C25 8F184C26 8F184C27 8F19A022 8F19A026 8F19A040'.split())}
if __name__=='__main__':
    stable=0
    for n in range(1,361):
        cards=inspect(n)
        stable=stable+1 if len(cards)==8 else 0
        print(time.strftime('%T'),n,'READY',cards,'STABLE',stable,flush=True)
        if stable>=2:
            print('ALL_8_NPU_READY_PASS')
            break
        time.sleep(8)
    else: raise RuntimeError('STOP_NO_8_NPU')
