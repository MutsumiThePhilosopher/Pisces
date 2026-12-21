import hashlib,json,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def main():
 seed=sys.stdin.read().strip();h=hashlib.sha256(seed.encode()).hexdigest();assert h==(ROOT/"prereg/blind_seed_composite_d01.sha256").read_text().strip()
 reg=ROOT/"prereg/composite_d01_freeze.json";assert hashlib.sha256(reg.read_bytes()).hexdigest()=="28eb63195f4096fac813e549411de89ac05a5050331779244f88e41aa59b1b4c"
 r=json.load(open(reg));s={c["seed"]:c for c in r["variants"]["state"]["candidates"]};x={c["seed"]:c for c in r["variants"]["x_control"]["candidates"]};result=[]
 for k in sorted(s):
    cmd=[sys.executable,"-B",str(ROOT/"closed/context/run_d01.py"),"--state-model",str(ROOT/s[k]["path"]),"--control-model",str(ROOT/x[k]["path"]),"--state-sha256",s[k]["sha256"],"--control-sha256",x[k]["sha256"],"--runtime-path","/tmp/p01-deps","--results",str(ROOT/f"results/sealed-composite-d01-s{k}"),"--namespace","confirm","--seed-stdin","--confirm-commitment",h,"--commit-file",str(ROOT/"prereg/blind_seed_composite_d01.sha256")]
    p=subprocess.run(cmd,input=seed+"\n",text=True,cwd=ROOT/"closed/context");result.append({"seed":k,"exit":p.returncode})
 (ROOT/"results/sealed-composite-d01-run.json").write_text(json.dumps(result,indent=2))
if __name__=="__main__":main()
