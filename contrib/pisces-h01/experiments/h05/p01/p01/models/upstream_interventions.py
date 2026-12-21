"""Review-only G6/G7 adapters for exact pinned upstream cells.
No network, no production integration, no training on import. No torch needed
to inspect this module. An available, verified local checkout is mandatory.
"""
from __future__ import annotations
from contextlib import contextmanager
from dataclasses import dataclass, field
import hashlib
import importlib
from pathlib import Path
import subprocess
import sys
import types
from typing import Any
from p01_schema import EVENT_DIM, QUERY_DIM, NCLASS

PINS = {
    "cmm": ("continuous-memory-machines","2bdb6a4d9720aa5014cdb13fc9edcea701952fc7"),
    "plastic":("plastic-rnns","bbd20a0cefab40398e27b8118ecd2ed92d5729c0"),
}
class UpstreamUnavailable(RuntimeError):
    pass

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def verify_source(condition: str, checkout: Path, expected_files: dict):
    """Read-only exact pin + P0 recorded cell file hashes. No fetch."""
    _,pin=PINS[condition]
    if not (checkout/".git").exists():
        raise UpstreamUnavailable("pinned upstream checkout absent")
    try:
        head=subprocess.check_output(["git","-C",str(checkout),"rev-parse","HEAD"],text=True).strip()
        dirty=subprocess.check_output(["git","-C",str(checkout),"status","--porcelain","--untracked-files=normal"],text=True).strip()
    except (OSError,subprocess.CalledProcessError) as e:
        raise UpstreamUnavailable("source verification unavailable") from e
    if head!=pin or dirty:
        raise UpstreamUnavailable("wrong commit or dirty checkout")
    must={"base.py","ctm.py"}
    if condition=="cmm":must|={"cmm.py","utils.py"}
    if not must.issubset(expected_files):
        raise UpstreamUnavailable("incomplete pinned cell hash manifest")
    for name,want in expected_files.items():
        p=checkout/"models"/"cells"/name
        if p.name!=name or not p.is_file() or sha(p)!=want:
            raise UpstreamUnavailable("source hash mismatch for "+name)
    return head

def load_cell(family, checkout, expected_files, kind="full", d_input=32, d_model=16,memory_length=3,ltm_tokens=3):
    """Load actual verified source; reject unavailable upstream without fallback."""
    checkout=Path(checkout)
    verify_source(family,checkout,expected_files)
    try: import torch
    except ImportError as e: raise UpstreamUnavailable("local CPU torch unavailable") from e
    if torch.get_default_device().type!="cpu":
        raise UpstreamUnavailable("default device is not CPU")
    # Upstream package initializers load the full unrelated vision/Hydra stack.
    # Match P0's minimal import adapter using the actual unmodified Python cells.
    # Do not mix CMM and plastic packages in one process.
    name,pin=PINS[family]
    if any(k=="models" or k.startswith("models.") for k in sys.modules):
        old=sys.modules.get("models")
        if not hasattr(old,"_h05_source") or old._h05_source!=str(checkout.resolve()):
            raise UpstreamUnavailable("ambiguous package namespace; start a clean process")
    else:
        for pkg,loc in [("models",checkout/"models"),("models.cells",checkout/"models"/"cells")]:
            m=types.ModuleType(pkg)
            m.__path__=[str(loc.resolve())]
            m._h05_source=str(checkout.resolve())
            sys.modules[pkg]=m
    ctm=importlib.import_module("models.cells.ctm")
    if family=="cmm":
        if kind=="full":
            cmm=importlib.import_module("models.cells.cmm")
            return cmm.ContinuousMemoryMachine(d_input,d_model,memory_length,0.,
                       num_long_term_memory_tokens=ltm_tokens,memory_transformer_layers=1,num_heads=2)
        if kind=="ext":
            return ctm.ContinuousThoughtMachine(d_input,d_model,memory_length+ltm_tokens,0.)
        raise ValueError(kind)
    if kind not in ("full","ext","base"):raise ValueError(kind)
    # P0 equal persistent state bytes: d^2*3 + short-term activation/trace
    # vs 3*d + extended trace.
    length=memory_length if kind in ("full","base") else memory_length+3*(d_model-1)
    return ctm.ContinuousThoughtMachineCell(d_input,d_model,length,0.,
                plastic=kind=="full",nlm_init_identity=True)

def source_status(family, checkout, expected_files):
    try:
        return {"status":"AVAILABLE","pin":verify_source(family,Path(checkout),expected_files)}
    except UpstreamUnavailable as e:
        return {"status":"NOT_RUN","reason":str(e),"pin":PINS[family][1]}

def clone_state(state):
    return tuple(x.clone() for x in state)

def state_nbytes(state):
    return sum(x.numel()*x.element_size() for x in state)

def model_digest(module):
    """Includes slow weights and buffers, tested before/after readout."""
    h=hashlib.sha256()
    for name,tensor in sorted(module.state_dict().items()):
        a=tensor.detach().cpu().contiguous().numpy()
        h.update(name.encode());h.update(a.dtype.str.encode())
        h.update(str(a.shape).encode());h.update(a.tobytes())
    return h.hexdigest()

@dataclass
class Audit:
    stage: str
    mode: str
    calls: int=0
    blocks: int=0
    expected_block_calls: int=0
    discarded_nonzero_rewrites: int=0
    weight_injection: list[dict]=field(default_factory=list)
    query_steps: int=0

    def assert_calls(self,steps):
        if self.calls!=steps:
            raise RuntimeError(f"actual intervention calls {self.calls} != planned {steps}")
        self.query_steps=steps

@contextmanager
def cmm_guard(cell, mode, stage="query"):
    """Prevent within-query B reconstitution in all memory transformer blocks.

    Rationale: self-attention computes outputs in parallel from block input, so
    restoring B after each block prevents STM-to-B writes from influencing later
    blocks. The memory-updater output hook also discards normalization/update of
    B before its recurrence. No query-derived B propagates into the next tick.
    Query no_read removes LTM tokens through the actual upstream flag.
    """
    if mode not in ("native","no_read","strict_readonly","no_persistent_write"):
        raise ValueError(mode)
    if stage=="query" and mode=="no_persistent_write":
        raise ValueError("query needs block-level reconstitution control")
    if not hasattr(cell,"memory_updater"):
        raise TypeError("expected actual CMM memory updater")
    import torch
    updater=cell.memory_updater
    if not hasattr(updater,"exclude_ltm_tokens") or not hasattr(updater,"blocks"):
        raise TypeError("pinned MemoryUpdater contract changed")
    ltm=updater.num_ltm_tokens
    if ltm<=0:raise ValueError("CMM has no LTM tokens")
    audit=Audit(stage,mode);handles=[]
    old_flag=updater.exclude_ltm_tokens
    if old_flag:
        raise RuntimeError("preexisting LTM exclusion contaminates intervention")
    updater.exclude_ltm_tokens=(mode=="no_read")
    def block_hook(mod,args,out):
        source=args[0]
        # One sink token, L B tokens, then STM. Position embeddings separate.
        if source.ndim!=3 or out.shape!=source.shape or source.shape[1]<=1+ltm:
            raise RuntimeError("unexpected block token layout")
        b0=source[:,1:1+ltm];b1=out[:,1:1+ltm]
        audit.blocks+=1
        if not torch.equal(b0,b1):
            audit.discarded_nonzero_rewrites+=1
        # Preserve sink and actual STM output, restore exact B slice.
        return torch.cat([out[:,:1],b0,out[:,1+ltm:]],dim=1)
    def updater_hook(mod,args,out):
        stm_in,ltm_in=args
        stm_out,ltm_out=out
        if ltm_in.ndim!=3 or ltm_in.shape[1]!=ltm or stm_out.shape!=stm_in.shape or ltm_in.shape!=ltm_out.shape:
            raise RuntimeError("unexpected updater contract")
        audit.calls+=1
        if mode=="no_read" and not mod.exclude_ltm_tokens:
            raise RuntimeError("LTM was not excluded")
        if mode!="native":
            if not torch.equal(ltm_in,ltm_out):
                audit.discarded_nonzero_rewrites+=1
            return stm_out,ltm_in
        return out
    try:
        if mode=="strict_readonly":
            for block in updater.blocks: handles.append(block.register_forward_hook(block_hook))
        handles.append(updater.register_forward_hook(updater_hook))
        yield audit
    finally:
        for h in handles:h.remove()
        updater.exclude_ltm_tokens=old_flag

def cmm_replace_B(state, mode, donor=None):
    import torch
    if len(state)!=6 or state[2].ndim!=3:
        raise RuntimeError("expected pinned CMM six tensors")
    copy=clone_state(state)
    if mode=="clear_B": value=torch.zeros_like(copy[2])
    elif mode=="swap_B":
        if donor is None or donor[2].shape!=copy[2].shape:
            raise ValueError("matched donor B required")
        value=donor[2].clone()
    elif mode in ("native","readonly","no_read"):
        value=copy[2]
    else:raise ValueError(mode)
    return (*copy[:2],value,*copy[3:])

def cmm_query(core,state,q,ticks,condition,donor=None):
    """0 additional tick = one usable query-conditioned cell step.
    All direct B tests compare with 'readonly' native-B query baseline.
    """
    import torch
    if ticks<0:raise ValueError(ticks)
    if core.training:raise RuntimeError('direct causal ablation requires eval mode')
    original=clone_state(state)
    s=cmm_replace_B(state,condition,donor)
    initial_B=s[2].clone()
    mode="native" if condition=="native" else "no_read" if condition=="no_read" else "strict_readonly"
    x=core.query_proj(q)
    weights=model_digest(core)
    outputs=[]
    try:
        with cmm_guard(core.cell,mode) as audit:
            for _ in range(ticks+1):
                logits,s=core.step(x,s)
                outputs.append(logits)
                if mode!="native" and not torch.equal(s[2],initial_B):
                    raise RuntimeError("query B was rewritten")
        audit.assert_calls(ticks+1)
        audit.expected_block_calls=(ticks+1)*len(core.cell.memory_updater.blocks) if mode=="strict_readonly" else 0
        if audit.blocks!=audit.expected_block_calls:
            raise RuntimeError("not every transformer block frozen")
    finally:
        if any(not torch.equal(a,b) for a,b in zip(state,original)):
            raise RuntimeError("persistent query state was modified")
        if model_digest(core)!=weights:
            raise RuntimeError("slow weights/buffers changed during query")
    return outputs,s,audit

def cmm_history(core,state,events,condition):
    """Compare B history native vs retention-disabled vs actual no-rewrite.
    No_persistent_write can still write B inside a multi-layer update before
    returning; strict_readonly freezes it after each transformer block too.
    """
    if condition not in ("native","no_persistent_write","strict_readonly"):
        raise ValueError(condition)
    mode=condition;s=clone_state(state)
    with cmm_guard(core.cell,mode,stage="history") as audit:
        for x in events:s=core.observe(s,x)
    audit.assert_calls(len(events))
    return s,audit

def _effective_delta(mod, P):
    """Diagnostic: actual supplied P effect under exact pinned PlasticLinear.
    This is source-matched W arithmetic, not a behavioral pass.
    """
    import torch
    if P is None:return 0.
    with torch.no_grad():
        W=mod.weights_fixed.detach().unsqueeze(0).expand(P.shape[0],-1,-1)
        if mod.adaptive_scaling:
            scale=torch.norm(W,p="fro",dim=(-2,-1),keepdim=True)*mod.beta.detach()/(torch.norm(P,p="fro",dim=(-2,-1),keepdim=True)+1e-6)
            wp=W+scale*P
        else:
            wp=W+mod.fixed_scale_factor*P
        if mod.normalize_weights:
            w0=W/(torch.norm(W,p="fro",dim=(-2,-1),keepdim=True)+1e-6)
            wp=wp/(torch.norm(wp,p="fro",dim=(-2,-1),keepdim=True)+1e-6)
        else:w0=W
        return float((wp-w0).norm().item())

@contextmanager
def plastic_guard(cell, mode, replacement=None, stage="query"):
    """Intervene on what synapses actually consumes, on every tick.

    off/clear/fixed swap do not permit a regenerated sync P to enter weights.
    Raw sync accumulators/latent activation remain unless separate control is used.
    """
    if mode not in ("native","off","clear","fixed"):raise ValueError(mode)
    if not getattr(cell,"plastic",False):raise TypeError("no Plastic CTM weight path")
    import torch
    mod=cell.synapses
    if not hasattr(mod,"weights_fixed"):raise TypeError("expected PlasticLinear")
    if mode=="fixed" and replacement is None:raise ValueError("fixed P required")
    audit=Audit(stage,mode)
    def hook(mod,args,kwargs):
        if "weights_plastic" not in kwargs:
            raise RuntimeError("actual PlasticLinear weights_plastic path missing")
        p=kwargs["weights_plastic"]
        if p is None or p.ndim!=3 or p.shape[1:]!=mod.weights_fixed.shape:
            raise RuntimeError("actual injected P shape/path changed")
        if mode=="native":use=p
        elif mode=="off":use=None
        elif mode=="clear":use=torch.zeros_like(p)
        else:
            if p.shape!=replacement.shape:raise RuntimeError("fixed P batch/shape mismatch")
            use=replacement
        if use is not None and not torch.isfinite(use).all():
            raise RuntimeError("nonfinite injected weights")
        audit.calls+=1
        audit.weight_injection.append({
            "native_p_norm":float(p.detach().norm()),
            "actual_p_norm":0. if use is None else float(use.detach().norm()),
            "exact_native":use is not None and torch.equal(use,p),
            "effective_weight_delta_from_base":_effective_delta(mod,use),
        })
        return args,{**kwargs,"weights_plastic":use}
    handle=mod.register_forward_pre_hook(hook,with_kwargs=True)
    try:yield audit
    finally:handle.remove()

def plastic_query(core,state,q,ticks,condition,donor=None):
    """Persistent state identical at direct P boundary, except named sync control."""
    import torch
    if len(state)!=5 or ticks<0:raise RuntimeError("pinned Plastic CTM state required")
    if core.training:raise RuntimeError("direct causal ablation requires eval mode")
    prev=clone_state(state);s=clone_state(state);x=core.query_proj(q)
    mode="native";replacement=None
    d=core.cell.d_model
    if condition in ("freeze_P","swap_P"):
        which=s if condition=="freeze_P" else donor
        if which is None or which[-1].shape!=s[-1].shape:
            raise ValueError("same-shape donor P required")
        mode="fixed";replacement=which[-1].reshape(-1,d,d).clone()
    elif condition=="clear_P": mode="clear"
    elif condition=="off_query_P":mode="off"
    elif condition=="clear_raw_sync":
        s=(*s[:2], *(torch.zeros_like(item) for item in s[2:]))
    elif condition=="swap_raw_sync":
        if donor is None or [i.shape for i in donor]!=[i.shape for i in s]:
            raise ValueError("same-shape donor sync required")
        s=(*s[:2],*(i.clone() for i in donor[2:]))
    elif condition!="native":
        raise ValueError(condition)
    weights=model_digest(core); outputs=[]
    try:
        with plastic_guard(core.cell,mode,replacement) as audit:
            for _ in range(ticks+1):
                logits,s=core.step(x,s);outputs.append(logits)
        audit.assert_calls(ticks+1)
        if mode in ("off","clear") and any(r["effective_weight_delta_from_base"]!=0. for r in audit.weight_injection):
            raise RuntimeError("P unexpectedly affected actual transformation")
    finally:
        if any(not torch.equal(a,b) for a,b in zip(state,prev)):
            raise RuntimeError("persistent state mutated in query")
        if model_digest(core)!=weights:raise RuntimeError("slow weights changed in query")
    return outputs,s,audit

def plastic_history(core,state,events,mode,stage):
    """Stage=old/support: apply actual P intervention for all visible events."""
    s=clone_state(state)
    replacement=s[-1].reshape(-1,core.cell.d_model,core.cell.d_model).clone() if mode=="fixed" else None
    with plastic_guard(core.cell,mode,replacement,stage=stage) as audit:
        for e in events:s=core.observe(s,e)
    audit.assert_calls(len(events))
    return s,audit

def make_core(family, checkout, expected_files, kind="full", d_input=32,d_model=16,memory_length=3,ltm_tokens=3):
    """Construct optional research module; NO automatic execution/training."""
    cell=load_cell(family,checkout,expected_files,kind,d_input,d_model,memory_length,ltm_tokens)
    import torch
    from torch import nn
    @dataclass
    class QueryState:
        tensors:tuple
        condition:Any
        logits:Any
        additional_ticks:int=0

    class UpstreamCore(nn.Module):
        def __init__(self,cell):
            super().__init__()
            self.cell=cell
            self.event_proj=nn.Linear(EVENT_DIM,d_input)
            self.query_proj=nn.Linear(QUERY_DIM,d_input)
            self.head=nn.Linear(d_model,NCLASS)
        def initialize(self,batch=1):
            return tuple(x.expand(batch,*x.shape[1:]).contiguous() for x in self.cell.initialize_state())
        def step(self,x,state):
            z,state=self.cell(x,state)
            return self.head(z),state
        def observe(self,state,event):
            _,s=self.step(self.event_proj(event),state);return s
        def advance(self,state,ticks,elapsed_active_time=0.):
            # Local architecture probe only; elapsed never creates hidden events.
            s=state
            for _ in range(ticks):
                zero=s[0].new_zeros((s[0].shape[0],d_input))
                _,s=self.step(zero,s)
            return s
        def begin_query(self,state,q):
            # One usable direct q cell step; q projection is static condition.
            x=self.query_proj(q);y,s=self.step(x,clone_state(state))
            return QueryState(s,x,y,0)
        def think(self,qstate,ticks):
            y=qstate.logits;s=qstate.tensors
            for _ in range(ticks):y,s=self.step(qstate.condition,s)
            return QueryState(s,qstate.condition,y,qstate.additional_ticks+ticks)
        def readout_tensor(self,qstate):return qstate.logits
        def feedback(self,state,verified_event):return self.observe(state,verified_event)
        def checkpoint(self,state):return tuple(x.detach().cpu().numpy().copy() for x in state)
        def restore(self,snapshot,batch=1):
            ref=self.initialize(batch)
            if len(snapshot)!=len(ref):raise ValueError("bad state tensor count")
            out=[]
            for a,t in zip(snapshot,ref):
                z=torch.from_numpy(a.copy())
                if z.dtype!=t.dtype or z.shape!=t.shape or not torch.isfinite(z).all():raise ValueError("bad state")
                out.append(z)
            return tuple(out)
        def bytes(self,state):return state_nbytes(state)
        def query_bytes(self,qstate):
            return state_nbytes(qstate.tensors)+qstate.condition.numel()*qstate.condition.element_size()+qstate.logits.numel()*qstate.logits.element_size()
    m=UpstreamCore(cell)
    # Materialize lazy synapses before optimizer or fixed-weight hash.
    with torch.no_grad():m.observe(m.initialize(),torch.zeros(1,EVENT_DIM))
    return m
