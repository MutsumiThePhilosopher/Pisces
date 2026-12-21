"""Separate Torch G12 blind commitment; reuse identical independent scorer."""
import argparse,hashlib,json,sys,time,resource
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
from confirm import TorchAdapter,CONDITIONS,condition,hashfile
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--candidate",required=True);p.add_argument("--candidate-sha256",required=True)
    p.add_argument("--seed",required=True);p.add_argument("--out",required=True);a=p.parse_args()
    if a.seed=="-":a.seed=sys.stdin.read().strip()
    commit=hashlib.sha256(a.seed.encode()).hexdigest()
    assert commit==(ROOT/"prereg/blind_seed_g12_torch.sha256").read_text().strip()
    assert hashfile(a.candidate)==a.candidate_sha256
    t0=time.perf_counter();m=TorchAdapter(a.candidate,"base");results=[]
    for c in CONDITIONS:
        if not c[0].startswith(("F01","F02","F03","F04")):continue
        row=condition(m,a.seed,c,512,0);results.append(row)
        print(c[0],row["summary"]["base"]["accuracy"],flush=True)
    data={"candidate":a.candidate,"sha256":a.candidate_sha256,"kind":"base","k":0,"stage":"g12-torch","seed_commitment":commit,"diagnostic":False,"parameters":m.params(),"wall_seconds":time.perf_counter()-t0,"cpu_seconds":time.process_time(),"peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,"conditions":results}
    Path(a.out).write_text(json.dumps(data,allow_nan=False))
if __name__=="__main__":main()
