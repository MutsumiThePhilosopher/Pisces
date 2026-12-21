"""Conditional transfer of an actual trained context-write K0 model.

Keeps all learned tensors, not the dormant foundation.head alone. New learned
untied/recurrent blocks use normal initialization and must be trained; this
module is engineering compatibility only, not new advanced evidence.
"""
from pathlib import Path
import sys
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from models.deliberation_context import ContextDeliberation,load_core
def adapt(checkpoint,kind,seed=0):
    if kind not in ("recurrent","ff","shallow"):raise ValueError("kind")
    old=load_core(checkpoint)
    if old.kind!="shallow":raise ValueError("trained K0 checkpoint expected")
    if kind=="shallow":return old
    torch.manual_seed(seed)
    candidate=ContextDeliberation(old.foundation,kind=kind,hidden=old.hidden,max_ticks=old.max_ticks,
                                  idle_hidden=old.idle_hidden,freeze_foundation=old.freeze_foundation)
    missing,unexpected=candidate.load_state_dict(old.state_dict(),strict=False)
    if unexpected or not missing or not all(k.startswith("blocks.") for k in missing):raise ValueError("new tensors must be only blocks")
    # No future data required to prove shared tensors are exactly copied.
    common=old.state_dict()
    if not all(torch.equal(v,candidate.state_dict()[k]) for k,v in common.items()):raise ValueError("K0 copy")
    return candidate
