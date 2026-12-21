"""G67 independent fixed-registry evaluator. No secret in argv or ledger."""
import hashlib,json,sys,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    seed=sys.stdin.read().strip();commit=hashlib.sha256(seed.encode()).hexdigest()
    reg=ROOT/"p01/prereg/CUSTOM_G7_FROZEN.json"
    assert sha(reg)=="baed0f208e880efde742dc8d463894e15f11dd0083ff6b710a32e056530a2882"
    d=json.load(open(reg));assert commit==d["confirmation_seed_commitment"]==(ROOT/"prereg/blind_seed_g67.sha256").read_text().strip()
    for file,h in d["source_sha256"].items():assert sha(ROOT/file)==h
    assert len(d["candidates"])==6
    for c in d["candidates"]:
        assert sha(ROOT/c["weights_path"])==c["weights_sha256"]
        assert sha(ROOT/c["training_manifest"])==c["manifest_sha256"]
        out=ROOT/c["evaluation_out"];assert not (out/"evaluation.json").exists()
        args=c["blind_argv"];assert args[0]=="python"
        subprocess.run([sys.executable,"-B",*args[1:]],input=seed+"\n",text=True,check=True,cwd=ROOT)
        eval=json.load(open(out/"evaluation.json"));assert eval["seed_commitment"]==commit and eval["frozen_checkpoint_hash"]==c["weights_sha256"]
        assert all(sha(out/r["raw_file"])==r["raw_sha256"] for r in eval["case_results"] if r["n"])
        print("COMPLETED",c["kind"],c["seed"],flush=True)
if __name__=="__main__":main()
