"""Fresh blind custom G7 correction and both prior comparators, locked registry."""
import argparse,hashlib,json,sys,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 p=argparse.ArgumentParser();p.add_argument("--registry",required=True);p.add_argument("--registry-sha",required=True);a=p.parse_args()
 seed=sys.stdin.read().strip();commit=hashlib.sha256(seed.encode()).hexdigest();assert commit==(ROOT/"prereg/blind_seed_custom_g7_repair.sha256").read_text().strip()
 assert sha(a.registry)==a.registry_sha;d=json.load(open(a.registry));assert len(d["entries"])==9
 assert {(e["label"],e["seed"]) for e in d["entries"]}=={(v,s) for v in ("corrected","original","gru") for s in (617,641,689)}
 assert d["commitment_sha256"]==commit
 for file,h in d["files"].items():assert sha(ROOT/file)==h
 for c in d["entries"]:
    ck=ROOT/c["checkpoint"];assert sha(ck/"weights.npz")==c["weights_sha256"];assert sha(ck/"training.json")==c["training_sha256"]
    args=c["argv"];assert args[0]=="python" and "--blind" in args and args[args.index("--worlds")+1]=="512"
    out=ROOT/args[args.index("--out")+1];assert not (out/"evaluation.json").exists()
    subprocess.run([sys.executable,"-B",*args[1:]],input=seed+"\n",text=True,check=True,cwd=ROOT)
    ev=json.load(open(out/"evaluation.json"));assert ev["seed_commitment"]==commit and ev["frozen_checkpoint_hash"]==c["weights_sha256"]
    assert all(sha(out/r["raw_file"])==r["raw_sha256"] for r in ev["case_results"] if r["n"])
    print("COMPLETED",c["label"],c["seed"],flush=True)
if __name__=="__main__":main()
