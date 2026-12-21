"""Single lease, all pre-frozen candidate and conditional stratum runs."""
import hashlib,json,sys,subprocess,gzip,shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
expected={"recurrent":"fecf2ab5cbcff086e0fde9275359430b8b393b06637ece273dbf9973e01d854c","ff":"01aa6d3103acb42b7df1b887282d46e5da4a02f40323ae0e3d4393f83a2977fa","shallow":"f38e9a6a09c1923c38a7fb9a921b5ba60a89aa0dc0b2e493bf76d37170a4b803","idle":"97c805ed975e155795c6d72f40ae62ca16e9fa5af1c0a681edbb983278fce543"}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    secret=sys.stdin.read().strip()
    assert hashlib.sha256(secret.encode()).hexdigest()==(ROOT/"prereg/blind_seed_g35.sha256").read_text().strip()
    out=ROOT/"results/confirm_g35";out.mkdir(exist_ok=True)
    allruns=[]
    for fam,h in expected.items():
        registry=ROOT/f"prereg/g35_{fam}_freeze.json";assert sha(registry)==h
        d=json.loads(registry.read_text())
        for c in d["candidates"]:
            for file,hh in c["source_sha256"].items():assert sha(ROOT/file)==hh,(file,fam)
            path=ROOT/c["path"];assert sha(path)==c["sha256"]
            for strata in (False,True) if fam!="idle" else (False,):
                name=f'{fam}{"-strata" if strata else ""}-s{c["seed"]}'
                target=out/f"{name}.json";z=out/f"{name}.json.gz"
                args=[sys.executable,"-B",str(ROOT/("review/confirm_strata.py" if strata else "review/confirm_g35.py")),"--candidate",str(path),"--candidate-sha256",c["sha256"],"--seed","-","--k",str(d["k"]),"--out",str(target)]
                args+=(["--kind","deliberation"] if strata else ["--family",fam])
                assert not z.exists(),f"refuse overwrite {z}"
                subprocess.run(args,input=secret,text=True,check=True,cwd=ROOT)
                rawsha=sha(target)
                with open(target,"rb") as f,gzip.open(z,"wb",compresslevel=1) as g:shutil.copyfileobj(f,g)
                target.unlink()
                row={"name":name,"candidate":c["path"],"candidate_sha256":c["sha256"],"registry_sha256":h,"raw_json_sha256":rawsha,"gzip_sha256":sha(z),"path":str(z.relative_to(ROOT))}
                with (out/"raw_hashes.jsonl").open("a") as f:f.write(json.dumps(row)+"\n")
                print("COMPLETED",name,flush=True)
if __name__=="__main__":main()
