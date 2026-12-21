"""Offline availability or one-world untrained smoke. NO source fetch or training.
Invoke from P0.1 root. One upstream family per process avoids namespace collision.
"""
from __future__ import annotations
import argparse, importlib.util, json
from pathlib import Path
from p01.models.upstream_interventions import PINS,source_status,make_core,UpstreamUnavailable

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--source-root",type=Path,required=True)
    p.add_argument("--family",choices=tuple(PINS),required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--local-smoke",action="store_true")
    a=p.parse_args()
    family=a.family
    lock=json.loads(Path("p01/prereg/UPSTREAM_SOURCE_PINS.json").read_text())[family]
    source=a.source_root/PINS[family][0]
    info=source_status(family,source,lock["cell_files_sha256"])
    info["torch_available"]=importlib.util.find_spec("torch") is not None
    info["scope"]="pinned source availability; no upstream training"
    info["source_root_argument"]=str(a.source_root)
    if info["status"]!="AVAILABLE" or not info["torch_available"]:
        info["status"]="NOT_RUN"
        info["reason"]=info.get("reason","local torch unavailable")
    elif not a.local_smoke:
        info["status"]="NOT_RUN";info["reason"]="local source verify only; smoke not requested"
    else:
        try:
            import torch
            torch.set_num_threads(1);torch.set_num_interop_threads(1)
            torch.manual_seed(7193)
            m=make_core(family,source,lock["cell_files_sha256"])
            # One world, no optimization, no training. Diagnostics only.
            if family=="cmm":
                from p01_data import sample_history
                from p01.env.evaluate_mechanisms import evaluate_cmm_world,cmm_loss
                h,t=sample_history("diagnostic",19,"F04",entities=4,distractors=8)
                m.train();loss=cmm_loss(m,h,t,331,n=4,ticks=1);loss.backward()
                m.eval();result=evaluate_cmm_world(m,h,t,331,n=4,ticks=1)
            else:
                from p01.env.plastic_support import sample_support
                from p01.env.evaluate_mechanisms import evaluate_support_world,support_loss
                w=sample_support("diagnostic",19,"affine",8)
                m.train();loss=support_loss(m,w,331,ticks=1);loss.backward()
                m.eval();result=evaluate_support_world(m,w,331,ticks=1,family="plastic")
            info.update(status="PARTIAL",scope="one actual upstream untrained diagnostic forward/backward and hook test; no optimizer steps",
                loss=float(loss.detach()),gradient_paths={n: None if t.grad is None else float(t.grad.norm()) for n,t in m.named_parameters()},
                result=result)
        except UpstreamUnavailable as e:
            info.update(status="NOT_RUN",reason=str(e))
        except Exception as e:
            info.update(status="FAIL",reason=repr(e),scope="local upstream mechanism diagnostic errored; no claim")
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(info,indent=2,ensure_ascii=False))
    print(json.dumps({k:v for k,v in info.items() if k not in ("result","gradient_paths")},ensure_ascii=False))
    if info["status"]=="FAIL":raise SystemExit(1)

if __name__=="__main__":main()
