"""Dev-only adapter for frozen F07 trainer; never mutates its source or outputs."""
import argparse,sys,json
from pathlib import Path
from p01.models.context_fast import ContextFastCore
from p01.train import fast_adaptation as base

VARIANT="context-factorized-dense-product-v1"
CONFIG=ContextFastCore().config

def main():
    # The old module remains hash-identical. All training/test data generation,
    # supervision, optimizer, budgets and controls stay exactly the same.
    p=argparse.ArgumentParser(add_help=False)
    p.add_argument("command",choices=("train","evaluate"))
    p.add_argument("--kind",choices=("fast",),required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--checkpoint",type=Path)
    p.add_argument("--blind",action="store_true")
    a,_=p.parse_known_args()
    if a.blind:raise ValueError("new independent confirmation not registered")
    if a.out.exists():raise ValueError("new variant output must not already exist")
    if a.command=="evaluate":
        if a.checkpoint is None:raise ValueError("checkpoint required")
        m=json.loads((a.checkpoint/"training.json").read_text())
        if m.get("variant")!=VARIANT or m.get("variant_config")!=CONFIG:
            raise ValueError("variant mismatch")
    if base.make_model("fast").config.get("shared_key") is not None:
        raise RuntimeError("frozen base unexpectedly altered")
    base.make_model=lambda kind:ContextFastCore() if kind=="fast" else (_ for _ in ()).throw(ValueError(kind))
    base.main()
    filename="training.json" if a.command=="train" else "evaluation.json"
    dest=a.out/filename
    obj=json.loads(dest.read_text())
    obj.update(variant=VARIANT,variant_config=CONFIG,scope="development only",source="custom factorized dense correction not Sakana")
    dest.write_text(json.dumps(obj,indent=2))
if __name__=="__main__":main()
