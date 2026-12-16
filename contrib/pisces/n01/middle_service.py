"""One immutable H16 intervention for both native and final generation.

The worker receives an operator-selected weights directory at construction,
never a path from a model answer. It has no ledger, devices or authority.
The meaning observer continues using the original measurement contract.
"""
from contextlib import contextmanager
from hashlib import sha256
import math
from pathlib import Path
import time

from safetensors.torch import load,load_file
import torch
from torch.nn import functional as F

from . import backbone,daily_adapter as wire,middle as m,middle_fit
from .conjecture import digest


def packet(version,origin,request):
    value = dict(format=m.VERSION,version=version,origin=origin,material=digest(request))
    return dict(value,seal=digest(value))


def check(obj,request):
    if (obj!=packet(obj["version"],obj["origin"],request)
            or not request["records"] or len(request["records"])>=m.MAX_SLOTS):
        raise ValueError("unbound N04 read")


def returned(obj,read,reply):
    if (obj.get("format")!=m.VERSION or obj.get("read")!=read["seal"]
            or obj.get("version")!=read["version"] or obj.get("prompt")!=reply["context"]
            or obj.get("answer")!=digest(reply["answer"]) or obj.get("steps")!=reply["tokens"][1]
            or obj.get("seal")!=digest({k:v for k,v in obj.items() if k!="seal"})):
        raise ValueError("unbound N04 output")
    return wire.decode_write(obj["write"]) if obj.get("write") else None


class Installed:
    """Load once, between jobs. Never mutate the mmap-backed original."""
    def __init__(self,worker,directory,version,spec):
        start = time.monotonic()
        root = Path(directory)
        meta = middle_fit.read(root/"manifest.json")
        tensor = root/"inference.safetensors"
        self.encoder = middle_fit.encoder_identity(worker.root,spec)
        if (root.is_symlink() or root.stat().st_mode&0o077 or
                digest(meta)!=version or meta["interface"]!=m.VERSION or not meta["master"] or
                meta["model"]["encoder"]!=self.encoder or tensor.is_symlink() or
                middle_fit.seal(tensor)!=meta["inference"]):
            raise ValueError("not the pinned service bundle")
        self._install(worker,version,meta,load_file(tensor),start)

    @classmethod
    def from_memory(cls,worker,version,spec,meta,raw):
        """Install the very same inference bytes without materializing a file.

        The training encoder and the executing encoder have separate
        identities. Verify the former against the actual code and assets
        before admitting a second, CUDA-specific numerical environment.
        """
        start = time.monotonic()
        if (digest(meta)!=version or meta["interface"]!=m.VERSION or not meta["master"]
                or sha256(raw).hexdigest()!=meta["inference"]):
            raise ValueError("unbound inference weights")
        trained = meta["model"]
        if (trained["device"]!="cpu" or spec["device"]!="cuda:0"
                or str(worker.vision.model.device)!=spec["device"]
                or any(trained[k]!=spec[k] for k in ("revision","expected_sha256",
                    "model_parameters","dtype","backbone","processor","transformers"))
                or middle_fit.encoder_identity(worker.root,trained)!=trained["encoder"]):
            raise ValueError("unverified encoder transfer")
        result = cls.__new__(cls)
        result.encoder = middle_fit.encoder_identity(worker.root,spec)
        result._install(worker,version,meta,load(raw),start)
        return result

    def _install(self,worker,version,meta,params,start):
        self.version = version
        self.model = worker.vision.model
        self.proj = m.validate_backbone(self.model)
        self.base = self.proj.weight
        w = params.pop("service")
        if (self.base.dtype!=torch.bfloat16 or w.dtype!=self.base.dtype or
                w.shape!=self.base.shape or not torch.isfinite(w).all() or
                m.fingerprint(w)!=meta["matrix"] or m.fingerprint(self.base)!=meta["original"]
                or meta["matrix"]==meta["original"]):
            raise ValueError("wrong matrix lineage")
        self.matrix = meta["matrix"]
        self.updated = torch.nn.Parameter(w.to(self.base.device),requires_grad=False)
        self.reader = m.Middle().requires_grad_(False)
        self.reader.load_state_dict({k.removeprefix("reader."):v for k,v in params.items()})
        self.reader.eval().to(self.model.device)
        if not float(self.reader.gate) or not all(torch.isfinite(t).all() for t in self.reader.parameters()):
            raise ValueError("inactive or corrupt reader")
        self.items = {}
        self.seconds = time.monotonic()-start
        self.held = False

    @contextmanager
    def use(self):
        if self.held or self.proj.weight is not self.base:
            raise RuntimeError("another forward owns the model")
        self.held = True
        self.proj.weight = self.updated
        try:
            yield
        finally:
            self.proj.weight = self.base
            backbone.reset(self.model)
            self.held = False

    def visual(self,worker,imprint,label):
        """One visual source, local mRoPE, no answer, no other input."""
        from . import middle_forward
        feed = worker.vision.expand([imprint],m.content(label),limit=1536)
        model = self.model
        positions,_ = model.model.get_rope_index(feed["input_ids"],
               image_grid_thw=feed["image_grid_thw"],attention_mask=feed["attention_mask"],
               mm_token_type_ids=feed["mm_token_type_ids"])
        if positions.size(0)==3:
            timeline = torch.arange(positions.size(-1),device=model.device).view(1,1,-1)
            positions = torch.cat((timeline,positions),0)
        identity = dict(encoder=self.encoder,imprint=imprint.descriptor(),
                 tokens=m.fingerprint(feed["input_ids"]),mask=m.fingerprint(feed["attention_mask"]),
                 positions=m.fingerprint(positions),shift=None)
        key = digest(identity)
        if key not in self.items:
            result = middle_forward.prefix(model,feed["input_ids"],embeddings=feed["inputs_embeds"],
                             positions=positions,attention=feed["attention_mask"])
            keep = feed["mm_token_type_ids"][0].bool()
            self.items[key] = m.summarize(result.h[0,keep]).cpu().clone()
            if len(self.items)>512:
                del self.items[next(iter(self.items))]
        return self.items[key],identity

    def encode(self,worker,req,images):
        records = req["records"]
        if not 0<len(records)<m.MAX_SLOTS:
            raise ValueError("no open content bank")
        batch,details = m.encode_items(self.model,worker.vision.processor.tokenizer,
                                      records,self.items,self.encoder)
        seen = set()
        for index,record in enumerate(records):
            if "figure" not in record:
                continue
            j = record["figure"]
            if (not 0<=j<len(images) or j in seen or images[j].seal!=record["version"]
                    or images[j].source!=record.get("encoding_source",record["source"])):
                raise ValueError("unbound observation slot")
            seen.add(j)
            value,key = self.visual(worker,images[j],record)
            batch[index] = value.to(batch.device)
            details[index].update(visual=key,encoding=digest(key),raster=record.get("raster"),
                                  processed=images[j].code.size(0),
                                  original=images[j].code.size(0))
        if seen!=set(range(len(images))):
            raise ValueError("missing visual slot")
        local = None
        if req.get("local") is not None:
            local = torch.tensor([req["local"]],device=batch.device)
        info = torch.tensor([[m.features(z,req["when"]) for z in records]],device=batch.device)
        bank = self.reader.writer(batch[None],info,state=local)
        if req.get("posterior") is not None:
            # One additional genuine continuous state, never a fan-out
            # pretending to represent independently sourced memories.
            state = torch.as_tensor(req["posterior"],device=batch.device)
            if state.shape!=(48,) or bank.slots.size(1)>=m.MAX_SLOTS:
                raise ValueError("posterior geometry")
            writer = self.reader.writer
            carry = writer.scale(writer.local(m.norm(state)))
            bank = m.Memory(torch.cat((bank.slots,carry[None,None]),1),
                            torch.cat((bank.mask,bank.mask.new_ones((1,1))),1))
        condition = req.get("conditioned")
        if condition:
            values = torch.as_tensor(condition["values"],device=batch.device)
            if (values.shape!=(len(condition["roles"]),48) or
                    condition["roles"] not in (["measurement","prediction"],["prediction"]) or
                    bank.slots.size(1)+len(values)>m.MAX_SLOTS):
                raise ValueError("wrong conditional forecast slots")
            writer = self.reader.writer
            carry = writer.scale(writer.local(m.norm(values)))
            bank = m.Memory(torch.cat((bank.slots,carry[None]),1),
                            torch.cat((bank.mask,bank.mask.new_ones((1,len(values)))),1))
        if not torch.isfinite(bank.slots).all():
            raise ValueError("bad slots")
        return bank,dict(items=details,shape=list(bank.slots.shape),values=m.fingerprint(bank.slots),
                     mask=bank.mask.tolist(),local=digest(req.get("local")),
                     posterior=digest(req.get("posterior")),conditional=digest(condition),encoder=self.encoder)


def coverage(tok,text,ids,regions):
    """Align the real chat template's input IDs, including multimodal padding.

    Character offsets are local to the already escaped evidence. Evidence
    outside an exact contiguous tokenization never advances a watermark.
    """
    if not regions:
        return []
    enc = tok.backend_tokenizer.encode(text,add_special_tokens=False)
    needles = enc.ids
    if not needles:
        raise ValueError("empty evidence")
    matches = [i for i,v in enumerate(ids) if v==needles[0] and ids[i:i+len(needles)]==needles]
    if len(matches)!=1:
        # A boundary newline may be merged into a neighboring template
        # token. Realign inside the exact *decoded* template in that case.
        stream = tok.decode(ids,skip_special_tokens=False,clean_up_tokenization_spaces=False)
        if stream.count(text)!=1:
            raise ValueError("template lost or repeated evidence")
        enc = tok.backend_tokenizer.encode(stream,add_special_tokens=False)
        if enc.ids!=ids:
            raise ValueError("cannot prove prompt coverage")
        at = stream.index(text)
        start = 0
    else:
        start,at = matches[0],0
    out = []
    for span in regions:
        lo,hi = span["from"],span["to"]
        if not 0<=lo<hi<=len(text) or digest(text[lo:hi])!=span["content"]:
            raise ValueError("evidence range changed")
        pos = [i for i,(l,r) in enumerate(enc.offsets) if l<hi+at and r>lo+at]
        if not pos or enc.offsets[pos[0]][0]>lo+at or enc.offsets[pos[-1]][1]<hi+at:
            raise ValueError("incomplete evidence span")
        l,h = start+pos[0],start+pos[-1]+1
        out.append(dict(span,begin=l,end=h,tokens=digest(ids[l:h])))
    return out


class Meter:
    """Capture each actual sample, including the last unforwarded token."""
    def __init__(self,owner):
        self.owner = owner

    def __call__(self,ids,scores,**kwargs):
        self.owner.sample(ids)
        return self.owner.worker.halt.is_set()


class Session:
    def __init__(self,worker,request,items):
        self.worker = worker
        self.images = items
        self.model = worker.vision.model
        self.tok = worker.vision.processor.tokenizer
        self.memory = request["neural"]
        self.request = req = request["middle"]
        check(self.memory,req)
        self.text = request["prompt"]
        self.installed = owner = worker.installed
        if self.memory["version"]!=owner.version or req["version"]!=owner.version:
            raise ValueError("incompatible writer")
        self.started = time.monotonic()
        self.stage = None
        self.out = dict(version=owner.version,request=self.memory["seal"],matrix=owner.matrix,
                  material=digest(req),source=req["episode"],tokenizer=owner.encoder,
                  prompt=digest(self.text),grid=[z.descriptor() for z in items],
                  generation_start=time.time_ns()//1000,cache="reconstruct",phases={})
        self.values = []
        self.pending = []
        self.offset = 0
        self.current = None
        self.calls = []
        self.matrix_calls = 0

    def prefill(self,feed,phase):
        if self.stage==phase:
            raise ValueError("unexpected duplicate phase")
        ids = feed["input_ids"][0].tolist()
        zones = coverage(self.tok,self.text,ids,self.request["spans"])
        self.stage = phase
        self.calls = []
        self.matrix_calls = 0
        self.current = dict(input=ids,grid=feed.get("image_grid_thw",torch.empty(0)).tolist(),
                    mask=feed["attention_mask"][0].tolist(),presented=zones,
                    sampled=[],forwarded=0,steps=0,complete=False,read_steps=0,matrix_steps=0)
        self.out["phases"][phase] = self.current

    def sample(self,ids):
        p = self.current
        at = len(p["input"])+len(p["sampled"])
        if ids.size(1)!=at+1 or ids.size(0)!=1:
            raise ValueError("unsupported sampling path")
        p["sampled"].append(int(ids[0,-1]))

    def positions(self,module,args,kw):
        if self.current is None or self.current["steps"]:
            return
        pos = kw.get("position_ids")
        if pos is None:
            raise ValueError("positions absent")
        self.current["positions"] = dict(shape=list(pos.shape),sha=m.fingerprint(pos))

    def apply(self,module,args,out):
        if self.current is None:
            raise ValueError("unbound H16")
        x = self.installed.reader.read(out,self.bank)
        delta = (x[0,-1].float()-out[0,-1].float())
        self.calls.append(torch.stack((delta.square().mean(),(delta!=0).float().mean())))
        self.current["read_steps"] += 1
        return x

    def matrix(self,module,args,out):
        if module.weight is not self.installed.updated:
            raise ValueError("wrong service projection")
        self.matrix_calls += 1
        self.current["matrix_steps"] += 1

    def output(self,module,args,out):
        p = self.current
        if not p["steps"]:
            if out.size(1)!=len(p["input"]):
                raise ValueError("unexpected prefill length")
        elif out.size(1)!=1:
            raise ValueError("expected single-token decode")
        elif self.stage=="answer":
            self.values.append(out[0].detach().clone())
        p["steps"] += 1
        p["forwarded"] += out.size(1)

    def done(self,emitted,*,closed,answer_start=None,appended=()):
        p = self.current
        n = len(emitted)
        if (p["sampled"]!=list(emitted) or p["steps"]!=n or len(self.calls)!=n or
                self.matrix_calls!=n or p["forwarded"]!=len(p["input"])+n-1 or
                "positions" not in p):
            raise ValueError("incomplete native trace")
        strength,fraction = torch.stack(self.calls).mean(0).tolist()
        p.update(complete=True,closed=closed,stop="natural" if closed else "allowance",
                 rms=math.sqrt(strength),fraction=fraction,appended=list(appended))
        if answer_start is not None:
            p.update(answer_start=answer_start)

    @contextmanager
    def capture(self):
        owner = self.installed
        self.bank,self.out["memory"] = owner.encode(self.worker,self.request,self.images)
        net = self.model.model.language_model
        with owner.use():
            hooks = []
            try:
                hooks.append(net.register_forward_pre_hook(self.positions,with_kwargs=True))
                hooks.append(net.layers[m.CUT-1].register_forward_hook(self.apply))
                hooks.append(owner.proj.register_forward_hook(self.matrix))
                hooks.append(net.norm.register_forward_hook(self.output))
                yield
            finally:
                for h in hooks:
                    h.remove()

    def seal(self,stop):
        phases = self.out["phases"]
        for k,p in phases.items():
            n = max(0,p["forwarded"]-len(p["input"]))
            p["forwarded_samples"] = n
            p["pending"] = p["sampled"][n:]
            if not p["steps"]:
                p["presented"] = []
            if not p["complete"]:
                p["stop"] = stop
            # This text is the local model's output. No reconstructed text
            # from a later answer is ever added to it.
            if k=="thinking":
                span = p["sampled"]
                if p.get("closed"):
                    span = span[:-1]
                retained = span[-896:]
                p["retained"] = retained
                p["text"] = self.tok.decode(retained,skip_special_tokens=False,
                                    clean_up_tokenization_spaces=False)
        if "thinking" in phases and "answer" in phases:
            a,b = phases["thinking"],phases["answer"]
            if a["input"]+a["sampled"]+a.get("appended",[])!=b["input"]:
                raise ValueError("unbound thought to answer handoff")
            a["consumed_on_rebuild"] = len(a["sampled"]) if b["steps"] else 0
        self.out.update(stop=stop,seconds=time.monotonic()-self.started)
        return dict(self.out,seal=digest(self.out))

    def write(self,reply):
        p = self.out["phases"]["answer"]
        body = dict(format=m.VERSION,version=self.installed.version,read=self.memory["seal"],
                   prompt=reply["context"],answer=digest(reply["answer"]),
                   steps=p["steps"],rms=p["rms"],fraction=p["fraction"],
                   bank=digest(self.out["memory"]),matrix=self.installed.matrix)
        offset = reply["answer_start"]
        if offset<len(self.values) and not reply["truncated"]:
            v = torch.cat(self.values[offset:]).float()
            pooled = torch.cat((F.adaptive_avg_pool1d(v.T,wire.SEGMENTS).T,v[-1:]))
            body["write"] = wire.encode_write(pooled)
        reply["neural"] = dict(body,seal=digest(body))


@torch.inference_mode()
def generate(worker,request,items):
    from . import deliberation
    session = Session(worker,request,items)
    worker.partial = None
    try:
        with session.capture():
            reply = deliberation.run(worker,dict(request,_session=session),items)
        session.write(reply)
        reply["native"] = session.seal("answer-limit" if reply["truncated"] else "complete")
        return reply
    except Exception:
        worker.partial = session.seal("interrupted" if worker.halt.is_set() else "failure")
        raise
