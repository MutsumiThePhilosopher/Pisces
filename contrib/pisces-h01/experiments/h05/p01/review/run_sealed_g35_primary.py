"""Representative frozen G35: first seed from every architecture, plus recurrent/idle other two seeds."""
import hashlib,json,sys,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def main():
    seed=sys.stdin.read().strip();commit=hashlib.sha256(seed.encode()).hexdigest();assert commit==(ROOT/"prereg/blind_seed_g35.sha256").read_text().strip()
    cases=[]
    for f in ("recurrent","ff","shallow","idle"):
        reg=json.load(open(ROOT/f"prereg/g35_{f}_freeze.json"))
        for c in reg["candidates"]:
            if c["seed"]!=11 and f in ("ff","shallow"):continue
            cases.append((f,c))
    failures=[]
    for f,c in cases:
        mode={"recurrent":"query","ff":"query","shallow":"shallow","idle":"idle"}[f]
        out=ROOT/f'results/sealed-g35-{f}-s{c["seed"]}'
        args=[sys.executable,"-B",str(ROOT/"closed/g35/run_g35.py"),"--mode",mode,"--core",str(ROOT/"models/deliberation.py"),"--model",str(ROOT/c["path"]),"--model-sha256",c["sha256"],"--dependency",str(ROOT/"models/core.py"),"--dependency",str(ROOT/"p01_schema.py"),"--runtime-path","/tmp/p01-deps","--results",str(out),"--namespace","confirm","--seed-stdin","--confirm-commitment",commit,"--max-state-bytes","1024","--max-active-bytes","8192"]
        r=subprocess.run(args,input=seed+"\n",text=True,cwd=ROOT/"closed/g35")
        if r.returncode:failures.append([f,c["seed"],r.returncode])
        print("BOUNDARY",f,c["seed"],r.returncode,flush=True)
    (ROOT/"results/sealed-g35-main-run.json").write_text(json.dumps({"cases":[[f,c["seed"]] for f,c in cases],"failures":failures},indent=2))
if __name__=="__main__":main()
