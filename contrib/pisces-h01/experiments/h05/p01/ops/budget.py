"""Local research command budget supervisor. No network or provider interface.
Run training through this launcher. Shared flock serializes accounting; two leases max.
Monitors process-tree CPU/RSS and total run wall time, preserves append-only records.
"""
from pathlib import Path
import argparse, contextlib, datetime, fcntl, json, os, resource, signal, subprocess, time, uuid
import psutil
ROOT=Path(__file__).resolve().parent.parent
BOOK=ROOT/'results'/'resource_ledger.jsonl'
LOCK=ROOT/'results'/'resource_ledger.lock'
MAX_WALL=2*3600; MAX_CPU=4*3600; MAX_RSS=6_000_000_000; MAX_DISK=4_000_000_000
DEADLINE=datetime.datetime.fromisoformat(os.environ.get("P01_DEADLINE_UTC","2026-12-21T07:51:00+00:00")).timestamp()
MAX_TRAIN=2
@contextlib.contextmanager
def locked():
    LOCK.parent.mkdir(exist_ok=True,parents=True)
    with LOCK.open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        try: yield
        finally: fcntl.flock(f,fcntl.LOCK_UN)
def read():
    return [json.loads(x) for x in BOOK.read_text().splitlines()] if BOOK.exists() else []
def record(row):
    with BOOK.open('a') as f: f.write(json.dumps(dict(row,ts=time.time()),sort_keys=True)+'\n'); f.flush(); os.fsync(f.fileno())
def status(records):
    start=next((r['ts'] for r in records if r.get('kind')=='budget'),None)
    running={}; spent=0.
    for r in records:
        key=r.get('run_id',r.get('pid'))
        if r.get('kind')=='start': running[key]=r
        elif r.get('kind')=='sample' and key in running: running[key]=dict(running[key],cpu=r['cpu'],rss=r['rss'])
        elif r.get('kind')=='finish': running.pop(key,None);spent+=r['cpu']
    return start,running,spent

def usage(p):
    cpu=rss=0
    for q in [p,*p.children(recursive=True)]:
        try:
            t=q.cpu_times(); cpu+=t.user+t.system+getattr(t,"children_user",0)+getattr(t,"children_system",0); rss+=q.memory_info().rss
        except psutil.Error: pass
    return cpu,rss

def disk_usage():
    base=sum(p.stat().st_size for p in ROOT.rglob('*') if p.is_file() and 'inputs' not in p.relative_to(ROOT).parts and not p.is_symlink())
    # Include regenerated CPU dependencies and private stage archive copies.
    extras=[Path(os.environ.get('P01_DEPS_DIR','/tmp/p01-deps'))]+[Path(x) for x in os.environ.get('P01_EXTRA_STORAGE','').split(os.pathsep) if x]
    return base+sum(p.stat().st_size for d in extras if d.exists() for p in d.rglob('*') if p.is_file() and not p.is_symlink())
def main():
    p=argparse.ArgumentParser();p.add_argument('--name',required=True);p.add_argument('--threads',type=int,choices=(1,2),default=1);p.add_argument('--wall',type=int,default=1200);p.add_argument('--cpu',type=int,default=1800);p.add_argument('command',nargs=argparse.REMAINDER);a=p.parse_args();cmd=a.command[1:] if a.command[:1]==['--'] else a.command
    if not cmd or a.wall<=0 or a.cpu<=0: p.error('command/limits required')
    with locked():
        records=read();start,running,spent=status(records)
        if start is None: record({'kind':'budget','wall_limit_s':MAX_WALL,'cpu_limit_s':MAX_CPU,'rss_limit_bytes':MAX_RSS,'disk_limit_bytes':MAX_DISK,'max_train':MAX_TRAIN,'scope':'local CPU study only'});start=time.time()
        # Refuse stale process records until explicitly reconciled; conservative accounting.
        if len(running)>=MAX_TRAIN or time.time()>=DEADLINE or time.time()-start>=MAX_WALL or spent+sum(x.get('cpu_cap',0) for x in running.values())+a.cpu>MAX_CPU: raise SystemExit('budget/lease unavailable')
        def limit():
            resource.setrlimit(resource.RLIMIT_CPU,(a.cpu,a.cpu+1))
            resource.setrlimit(resource.RLIMIT_AS,(MAX_RSS,MAX_RSS))
        env=dict(os.environ,OMP_NUM_THREADS=str(a.threads),MKL_NUM_THREADS=str(a.threads),OPENBLAS_NUM_THREADS=str(a.threads),NUMEXPR_NUM_THREADS=str(a.threads),CUDA_VISIBLE_DEVICES='',PYTHONHASHSEED='0',PYTHONNOUSERSITE='1')
        run_id=uuid.uuid4().hex
        child=subprocess.Popen(cmd,env=env,start_new_session=True,preexec_fn=limit);process=psutil.Process(child.pid)
        record({'kind':'start','name':a.name,'pid':child.pid,'run_id':run_id,'command':cmd,'cpu_cap':a.cpu,'threads':a.threads,'wall_cap':a.wall})
    t0=time.time();last_cpu=peak=0;reason='exit'
    try:
        while child.poll() is None:
            try: cpu,rss=usage(process);last_cpu=max(last_cpu,cpu);peak=max(peak,rss)
            except psutil.Error:break
            with locked():
                _,r,spent=status(read());others=[v for pid,v in r.items() if pid!=run_id];record({'kind':'sample','pid':child.pid,'run_id':run_id,'cpu':last_cpu,'rss':rss})
                if time.time()>=DEADLINE or time.time()-start>=MAX_WALL or time.time()-t0>=a.wall:reason='wall_limit'
                elif spent+last_cpu+sum(v.get('cpu',0) for v in others)>=MAX_CPU or last_cpu>=a.cpu:reason='cpu_limit'
                elif rss+sum(v.get('rss',0) for v in others)>MAX_RSS:reason='rss_limit'
                elif disk_usage()>MAX_DISK:reason='disk_limit'
            if reason!='exit': os.killpg(child.pid,signal.SIGTERM);break
            time.sleep(.5)
    finally:
        try:rc=child.wait(timeout=5)
        except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);rc=child.wait()
        # getrusage child after wait includes final CPU, unlike last sample.
        u=resource.getrusage(resource.RUSAGE_CHILDREN);cpu=max(last_cpu,u.ru_utime+u.ru_stime)
        with locked():record({'kind':'finish','name':a.name,'pid':child.pid,'run_id':run_id,'cpu':cpu,'peak_rss':peak,'peak_rss_kib_rusage':u.ru_maxrss,'wall':time.time()-t0,'reason':reason,'exit_code':rc})
    return rc
if __name__=='__main__':raise SystemExit(main())
