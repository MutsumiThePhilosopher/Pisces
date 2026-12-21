"""Independent evaluator for context correction: fresh secret supplied via stdin.
No invocation by trainer; reviewer only after frozen registry is locked."""
import sys,json,hashlib
from pathlib import Path
from p01.models.context_fast import ContextFastCore
from p01.train import fast_adaptation as base
from p01.train.context_fast_adaptation import CONFIG,VARIANT

def main():
    argv=sys.argv[1:]
    if not argv or argv[0]!="evaluate" or "--blind" not in argv or "--dev-seed" in argv:
        raise ValueError("only new blind independent evaluation")
    if argv[argv.index("--kind")+1]!="fast":raise ValueError("variant kind")
    c=Path(argv[argv.index("--checkpoint")+1])
    o=Path(argv[argv.index("--out")+1])
    if o.exists():raise ValueError("fresh output required")
    m=json.loads((c/"training.json").read_text())
    if m.get("variant")!=VARIANT or m.get("variant_config")!=CONFIG:
        raise ValueError("variant mismatch")
    if hashlib.sha256((c/"weights.npz").read_bytes()).hexdigest()!=m["weights_sha256"]:
        raise ValueError("weights changed")
    base.make_model=lambda kind:ContextFastCore()
    base.main()
    f=o/"evaluation.json";r=json.loads(f.read_text())
    r.update(variant=VARIANT,variant_config=CONFIG,source="custom context correction not Sakana")
    f.write_text(json.dumps(r,indent=2))
if __name__=="__main__":main()
