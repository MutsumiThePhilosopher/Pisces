"""Learned, provisional associations in the existing N04 journal projection.

Only occurrences are indexed. A code is a shared neural feature, not a
named class, a true statement, a source of authority or a proposed effect.
"""
from collections import OrderedDict, defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
import re

import torch
from torch import nn
from torch.nn import functional as F

from . import activities as a, reappraisal
from .conjecture import canonical, digest

VERSION = "pisces-association/1"
WIDTH, UNITS, ACTIVE = 1024, 64, 4
HORIZON, BATCH = 4096, 12
# Field names are read only to recover words from older author records.
# They are never features of the network or labels of a concept.
LEGACY = ("finding","idea","question","alternative","goal","next","expect","why","commitment")


def passages(text):
    """Bounded verbatim spans. Keep pieces of a long utterance separately."""
    if not isinstance(text,str):
        return
    for part in re.split(r"(?<=[。！？!?；;])|\n+",text[-896:]):
        part = part.strip()
        for start in range(0,len(part),160):
            piece = part[start:start+160].strip()
            if piece:
                yield piece


@dataclass(frozen=True)
class Fragment:
    source: str
    episode: str
    at: int
    kind: str
    text: str
    parents: tuple

    @property
    def key(self):
        return digest(self.text)

    def dependencies(self,h,known):
        links = [self.source,*self.parents]
        if self.kind in reappraisal.FIELDS:
            uid = reappraisal.claim(self.source,self.kind)
            if h.read(uid,known=known):
                links.append(uid)
        return tuple(dict.fromkeys(links))


def parts(uid,at,episode,kind,text,parents=()):
    distinct = dict.fromkeys(passages(text))
    for piece in list(distinct)[-12:]:
        yield Fragment(uid,episode,at,kind,piece,tuple(parents))


def authored(uid,at,row,premises=()):
    req = row["request"]
    parents = tuple(dict.fromkeys([*row.get("refs",()),*premises]))
    for field in ("prose",*LEGACY):
        value = req.get(field)
        if value:
            yield from parts(uid,at,row["turn"],field,value,parents)


def outcome(uid,at,turn,row):
    # A key press, device error or unknown completion is not a goal label.
    from . import native_memory
    from types import SimpleNamespace
    text = native_memory.visible_text(SimpleNamespace(speaker=a.REPORT),row)
    if text:
        yield Fragment(uid,turn,at,"receipt",text[:320],())


class Encoder:
    """Fixed local multilingual encoder. Called in the same maths slot as vision."""
    def __init__(self,path,files):
        from chapter_weights import verify, COMMON, WEIGHTS
        from transformers import AutoModel, AutoTokenizer
        path = Path(path)
        if (not path.is_absolute() or path.is_symlink() or
                set(files)!=set(COMMON+WEIGHTS["small"])):
            raise ValueError("unbound association encoder")
        for name,description in files.items():
            f = path/name
            if f.is_symlink() or not f.is_file():
                raise ValueError("redirected encoder asset")
            verify(f,*description)
        options = dict(local_files_only=True,trust_remote_code=False)
        self.tokenizer = AutoTokenizer.from_pretrained(path,padding_side="left",**options)
        self.model = AutoModel.from_pretrained(path,**options,use_safetensors=True,
                     dtype=torch.bfloat16,attn_implementation="sdpa").eval()
        if self.model.config.model_type!="qwen3" or self.model.config.hidden_size!=WIDTH:
            raise ValueError("wrong text encoder")
        self.tokens = 0

    @torch.inference_mode()
    def __call__(self,texts):
        if not 0<len(texts)<=BATCH or any(type(t)!=str or not 1<=len(t)<=320 for t in texts):
            raise ValueError("unbounded passage batch")
        from .native_memory import protected
        inputs = self.tokenizer([protected(t) for t in texts],padding=True,
                          truncation=True,max_length=256,return_tensors="pt")
        if not inputs.attention_mask[:,-1].all():
            raise ValueError("incorrect passage padding")
        self.tokens += int(inputs.attention_mask.sum())
        h = self.model(**inputs,use_cache=False).last_hidden_state[:,-1].float()
        y = F.normalize(h,dim=-1)
        if not torch.isfinite(y).all():
            raise ValueError("invalid association embedding")
        return y.contiguous()


class Codebook(nn.Module):
    """Sparse distributed concepts with an asymmetric predictive connection.

    Concept coordinates have no supplied names. The same unit may participate
    in many combinations. Keep a direct semantic path for entirely new cues.
    """
    def __init__(self):
        super().__init__()
        self.register_buffer("center",torch.zeros(WIDTH))
        self.atoms = nn.Parameter(F.normalize(torch.randn(UNITS,WIDTH)))
        self.edges = nn.Parameter(torch.zeros(UNITS,UNITS))

    def start(self,representations):
        """One deterministic diverse seed per unit, from the fit prefix only."""
        with torch.no_grad():
            self.center.copy_(representations.mean(0))
            x = F.normalize(representations-self.center)
            closest = x.new_full((len(x),),-2.)
            for p in self.atoms:
                p.copy_(x[closest.argmin()])
                closest = torch.maximum(closest,x@p)

    def forward(self,vectors):
        x = F.normalize(vectors-self.center)
        logits = x @ F.normalize(self.atoms).T
        values,ids = logits.topk(ACTIVE,dim=-1)
        return torch.zeros_like(logits).scatter(-1,ids,(values/.11).softmax(-1))

    def reconstruct(self,z):
        return F.normalize(z @ F.normalize(self.atoms))

    def relate(self,q,k):
        # Shared participation and order-dependent association are distinct.
        return .055*(F.normalize(q) @ F.normalize(k).T) + .13*(q @ self.edges.tanh() @ k.T)

    def background_corrected(self,x,y):
        # Subtract half the response of the mean *training* passage.
        # Keep the query scale consistent for novel, uncommon subjects.
        return (x - .5*self.center) @ y.T

    def score(self,x,y):
        return self.background_corrected(x,y) + self.relate(self(x),self(y))


def pack_rows(keys,values,version):
    """Bounded local embedding response. No text transport to a remote service."""
    import base64
    if not 0<len(keys)<=BATCH or values.shape!=(len(keys),WIDTH):
        raise ValueError("passage response geometry")
    raw = values.cpu().contiguous().numpy().astype("<f4").tobytes()
    data = dict(version=version,keys=keys,vectors=base64.b64encode(raw).decode("ascii"))
    return dict(data,seal=digest(data))


def unpack_rows(data,version):
    import base64
    import numpy as np
    keys = data["keys"]
    if (data["version"]!=version or type(keys)!=list or not 0<len(keys)<=BATCH or
            len(set(keys))!=len(keys) or data["seal"]!=digest({k:v for k,v in data.items() if k!="seal"})):
        raise ValueError("unbound experience vectors")
    raw = base64.b64decode(data["vectors"],validate=True)
    if len(raw)!=4*WIDTH*len(keys):
        raise ValueError("wrong experience vector length")
    y = torch.from_numpy(np.frombuffer(raw,dtype="<f4").copy()).view(len(keys),WIDTH)
    if not torch.isfinite(y).all() or not (y.norm(dim=-1)-1).abs().max()<1.e-4:
        raise ValueError("invalid association scale")
    return dict(zip(keys,y,strict=True))


def from_config(folder,version):
    """The owner authenticates the manifest. The worker rechecks its binding."""
    from . import middle_fit as fit
    root = Path(folder)
    path = root/"manifest.json"
    if root.is_symlink() or path.is_symlink() or root.stat().st_mode&0o077:
        raise ValueError("private association package required")
    meta = fit.read(path)
    if (digest(meta)!=version or meta["format"]!=VERSION or
            (meta["width"],meta["units"],meta["active"])!=(WIDTH,UNITS,ACTIVE)):
        raise ValueError("wrong association release")
    return meta


def encode(worker,request):
    """Bounded local-only math, never a request to a second agent."""
    if (not worker.release or len(worker.release)!=3 or worker.device!="cpu" or
            request["version"]!=worker.release[2] or
            set(request)!={"op","revision","version","passages"}):
        raise ValueError("unbound association request")
    entries = request["passages"]
    if (type(entries)!=list or not 1<=len(entries)<=BATCH or
            any(type(t)!=str or not 1<=len(t)<=320 for t in entries)):
        raise ValueError("invalid association batch")
    keys = [digest(t) for t in entries]
    if len(set(keys))!=len(keys):
        raise ValueError("duplicate embedding request")
    if getattr(worker,"passage_encoder",None) is None:
        directory,_,revision = worker.release
        cfg = from_config(Path(directory).parent/"implicit",revision)
        worker.passage_encoder = Encoder(cfg["assets"],cfg["files"])
    vectors = worker.passage_encoder(entries)
    return pack_rows(keys,vectors,request["version"])


def code(z):
    values,ids = z.topk(ACTIVE)
    return [[int(k),float(w)] for k,w in zip(ids,values)]


@dataclass(frozen=True)
class Recall:
    # Private projection metadata. Its sources do not become evidence labels.
    bindings: dict
    dependencies: tuple
    items: tuple

    def quotes(self):
        for i,r in enumerate(self.items):
            yield dict(联想到的旧片段="同次相伴" if i else "相近线索",来源=r.kind,
                       原文节选=r.text[:136],性质="暂定的历史原文，当时的用法不代表当前接口，不授权操作")


class Memory:
    """Disposable sparse projection of *one* journal.

    A cached vector has no authority to make content visible. There must be
    an eligible occurrence in this projection even for a precomputed vector.
    Fast pair weights are rederived from eligible co-activations at query time
    so cuts, different time frontiers and cold reloads need no inverse update.
    """
    def __init__(self,version,model,cache):
        self.version = version
        self.model = model.eval().requires_grad_(False)
        self.cache = cache
        self.online = OrderedDict()
        from collections import deque
        self.fragments = deque(maxlen=HORIZON)

    @classmethod
    def open(cls,root,version):
        from safetensors.torch import load_file
        from . import middle_fit as fit
        root = Path(root)
        cfg = from_config(root,version)
        for name in ("codes.safetensors","cache.safetensors","index.json"):
            file = root/name
            if (file.is_symlink() or file.stat().st_mode&0o077 or
                    fit.seal(file)!=cfg["content"][name]):
                raise ValueError("damaged association cache or weights")
        index = fit.read(root/"index.json")
        vectors = load_file(root/"cache.safetensors")["embedding"]
        with torch.random.fork_rng(devices=[]):
            model = Codebook()
        model.load_state_dict(load_file(root/"codes.safetensors"))
        if (vectors.dtype!=torch.float32 or vectors.shape!=(len(index),WIDTH) or not index or
                len(set(index))!=len(index) or not torch.isfinite(vectors).all() or
                not (vectors.norm(dim=-1)-1).abs().max()<1.e-4 or
                not all(torch.isfinite(t).all() for t in model.state_dict().values())):
            raise ValueError("wrong association geometry")
        return cls(version,model,dict(zip(index,vectors,strict=True)))

    def observe(self,fragments):
        self.fragments.extend(fragments)

    def valid(self,h,snap):
        now,known = snap["when"],snap["history"]
        available = {}
        for r in reversed(self.fragments):
            if r.at>now:
                continue
            roots = r.dependencies(h,known)
            for uid in roots:
                if uid not in available:
                    node = h.available(uid,now,known=known)
                    available[uid] = bool(node and node.happened<=now)
                if not available[uid]:
                    break
            else:
                yield r,roots

    def missing(self,h,snap):
        entries = {}
        for r,_ in self.valid(h,snap):
            k = r.key
            if k not in self.cache and k not in self.online:
                entries[k] = r.text
                if len(entries)==BATCH:
                    break
        return list(entries.values())

    def validated(self,reply,expected=None):
        values = unpack_rows(reply,self.version)
        if expected is not None and list(values)!=[digest(t) for t in expected]:
            raise ValueError("wrong association result")
        existing = {r.key for r in self.fragments}
        if not values.keys()<=existing or not values.keys().isdisjoint(self.cache):
            raise ValueError("unknown or precomputed passage")
        return values

    def accept(self,reply,expected=None):
        for key,row in self.validated(reply,expected).items():
            self.online[key] = row
            self.online.move_to_end(key)
        while len(self.online)>HORIZON:
            self.online.popitem(last=False)

    def vector(self,key):
        return self.online[key] if key in self.online else self.cache.get(key)

    @torch.inference_mode()
    def recall(self,h,snap):
        """Associative completion with no space of named concepts or actions.

        Multiple recent cues can activate a different past episode. For the
        winning episode use a Hebbian fast matrix with its diagonal in
        occurrence space removed. A related passage participates immediately,
        without optimizer steps or a request to write a belief.
        """
        valid = [(r,roots,self.vector(r.key)) for r,roots in self.valid(h,snap)]
        if not valid or valid[0][2] is None:
            return None
        latest = valid[0][0].episode
        group = [i for i,(r,_,v) in enumerate(valid) if r.episode==latest and v is not None]
        seen = {valid[i][0].key for i in group}
        cues = group[:ACTIVE]
        previous = [i for i,(r,_,v) in enumerate(valid)
                    if r.episode!=latest and r.key not in seen and v is not None]
        if not previous:
            return None
        def stack(ix):
            return torch.stack([valid[i][2] for i in ix])
        q,k = stack(cues),stack(previous)
        scores = self.model.score(q,k)
        qi,ki = divmod(int(scores.argmax()),len(k))
        cue,anchor = cues[qi],previous[ki]
        earlier = valid[anchor][0]
        companions = {}
        for idx in previous:
            r = valid[idx][0]
            if r.episode==earlier.episode and r.key!=earlier.key:
                companions.setdefault(r.key,idx)
        indexes = [cue,anchor]
        z = self.model(stack(indexes))
        meta = dict(version=self.version,query=code(z[0]),match=code(z[1]),
                    similarity=float(scores[qi,ki]))
        if companions:
            others = list(companions.values())
            y = stack(others)
            zn = self.model(y)
            # Fast associative memory for this particular episode. Project
            # through the other passages only, excluding self copies.
            bank = torch.cat((z[1:],zn),0)
            total = bank.sum(0)
            links = bank.T @ (total-bank)
            activated = z[0] @ links
            # The matched cue also retrieves the rest of the episode if its
            # wording differs too much to share a coordinate with the probe.
            completion = F.normalize((activated+z[1]@links)[None])[0]
            affinity = F.normalize(zn) @ completion
            cross = self.model.score(k[ki:ki+1],y)[0]
            at = int((cross+affinity).argmax())
            indexes.append(others[at])
            meta.update(companion=code(zn[at]),association=float(affinity[at]),
                        activation=code(completion),coactive=len(bank))
        # Every participant in the winning association (including the cue)
        # binds later use. A withdrawal removes this version of the link.
        sources = list(dict.fromkeys([cue,anchor,*companions.values()]))
        deps = tuple(dict.fromkeys(p for i in sources for p in valid[i][1]))
        meta.update(sources=[[valid[i][0].source,valid[i][0].key] for i in indexes],
                    participants=digest([[valid[i][0].source,valid[i][0].key] for i in sources]))
        return Recall(meta,deps,tuple(valid[i][0] for i in indexes[1:]))


def verify_study(root,version,release,legacy):
    """Check inputs, learned state, resources and evaluation at takeover."""
    from . import middle_fit as fit
    from chapter_weights import MODELS, verify, COMMON, WEIGHTS
    cfg = from_config(root,version)
    files = cfg["content"]
    for k in ("codes.safetensors","cache.safetensors","index.json","budget.json",
              "learning.json","steps.json","optimizer.safetensors","selection.json",
              "development-before.json","evaluation-dev.json","evaluation-held.json"):
        if files[k]!=release["files"]["implicit/"+k]:
            raise ValueError("unverified association study member")
    b = fit.read(root/"budget.json")
    trained = fit.read(root/"learning.json")
    steps = fit.read(root/"steps.json")
    held = fit.read(root/"evaluation-held.json")
    if (cfg["reader"]!=release["version"] or cfg["legacy"]!=legacy or
            cfg["entries"]!=len(fit.read(root/"index.json")) or
            (cfg["encoder"],cfg["revision"])!=MODELS["small"] or
            trained["encoder"]!=cfg["revision"] or
            cfg["tokens"]>b["embedding_tokens"] or trained["training"]!=files["budget.json"] or
            trained["state"]!=files["codes.safetensors"] or trained["log"]!=files["steps.json"] or
            trained["optimizer"]!=files["optimizer.safetensors"] or
            trained["through"]!=b["train_through"] or
            not 0<b["train_through"]<b["dev_through"]<b["held_through"]<=b["frontier"] or
            b["frontier"]!=release["history"]["stop"]["through"] or
            trained["steps"]!=b["steps"] or len(steps)!=b["steps"] or
            trained["seconds"]+cfg["seconds"]>b["wall_s"] or
            trained["exposures"]!=steps[-1]["exposures"] or
            trained["exposures"]>b["training_token_exposures"] or
            held["state"]!=trained["state"] or held["split"]!="held" or
            held["lower_exclusive"]!=b["dev_through"] or held["through"]!=b["held_through"]):
        raise ValueError("unbound experience study or budget")
    test = held["benchmarks"]["question"]
    if (not test["score"]["learned"]["mrr"]>test["random_mrr"] or
            not test["code_changes"] or not test["edge_changes"] or held["recurring"]<2):
        raise ValueError("inactive learned association")
    path = Path(cfg["assets"])
    if (not path.is_absolute() or path.is_symlink() or
            set(cfg["files"])!=set(COMMON+WEIGHTS["small"])):
        raise ValueError("incomplete text encoder")
    for filename,spec in cfg["files"].items():
        target = path/filename
        if not target.is_file() or target.is_symlink():
            raise ValueError("absent or redirected encoder asset")
        verify(target,*spec)
    Memory.open(root,version)
