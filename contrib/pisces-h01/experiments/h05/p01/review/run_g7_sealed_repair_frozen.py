import hashlib,json,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def main():
 seed=sys.stdin.read().strip();h=hashlib.sha256(seed.encode()).hexdigest();assert h==(ROOT/"prereg/blind_seed_custom_g7_repair.sha256").read_text().strip()
 reg=ROOT/"p01/prereg/CONTEXT_FAST_FROZEN.json";assert hashlib.sha256(reg.read_bytes()).hexdigest()=="db9dc43d4e38e91e8edbe474f205ed459c620b86a9edf2c3f82399ee73f9e442"
 r=json.load(open(reg));entries=[e for e in r["entries"] if e["label"]=="corrected"];result=[]
 for c in entries:
    k=c["seed"];cmd=[sys.executable,"-B",str(ROOT/"closed/g7_context/run_g7.py"),"--model",str(ROOT/c["checkpoint"]/"weights.npz"),"--model-sha256",c["weights_sha256"],"--namespace","confirm","--seed-stdin","--commitment",h,"--runtime-path","/tmp/p01-deps","--results",str(ROOT/f"results/sealed-g7-context-s{k}")]
    p=subprocess.run(cmd,input=seed+"\n",text=True,cwd=ROOT/"closed/g7_context");result.append({"seed":k,"exit":p.returncode})
 (ROOT/"results/sealed-g7-context-run.json").write_text(json.dumps(result,indent=2))
if __name__=="__main__":main()
