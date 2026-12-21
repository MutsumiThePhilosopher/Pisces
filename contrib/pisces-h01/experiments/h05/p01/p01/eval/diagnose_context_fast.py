"""Reuse frozen geometry diagnostic for this dev-only variant."""
import sys,json,hashlib
from pathlib import Path
from p01.models.context_fast import ContextFastCore
from p01.train.context_fast_adaptation import VARIANT,CONFIG
from p01.eval import diagnose_custom_fast as geom

def main():
    a=sys.argv[1:]
    checkpoint=Path(a[a.index("--checkpoint")+1])
    m=json.loads((checkpoint/"training.json").read_text())
    if m.get("variant")!=VARIANT or m.get("variant_config")!=CONFIG:
        raise ValueError("variant mismatch")
    if hashlib.sha256((checkpoint/"weights.npz").read_bytes()).hexdigest()!=m["weights_sha256"]:
        raise ValueError("weight hash")
    geom.make_model=lambda kind:ContextFastCore()
    geom.main()

if __name__=="__main__":main()
