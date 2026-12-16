"""One private offline handover for the ordinary owner.

Inspection never calls boot, inference, wake, a tool or a network client.
Selecting a release is a separate operator action under the existing owner
lock. It does not lift PAUSE. Only a pinned, reviewed release can be selected.
"""
from contextlib import contextmanager, ExitStack, closing
from dataclasses import dataclass
import fcntl
import json
import os
from pathlib import Path
import random
import sqlite3
from types import SimpleNamespace
import time

from . import desktop_bridge, desktop_input, desktop_pointer
from .conjecture import digest

FORMAT = "pisces-n04/1"
MARK = "n04.json"


def private(path,*,directory=False):
    if (path.is_symlink() or not (path.is_dir() if directory else path.is_file())
            or path.stat().st_uid!=os.getuid() or path.stat().st_mode&0o077):
        raise PermissionError("private, unredirected profile required")
    return path


def local(directory,name):
    key = Path(name)
    if not name or key.is_absolute() or ".." in key.parts or str(key)!=name:
        raise ValueError("unbound release member")
    parent = directory
    for part in key.parts[:-1]:
        parent = private(parent/part,directory=True)
    return private(directory/key)


def implementation():
    """Commit metadata is separate. This digest identifies actual loaded sources."""
    from .middle_fit import seal
    here = Path(__file__).resolve().parent
    base = here.parent
    repo = base.parents[1]
    files = [f for d in (base,here) for f in d.glob("*.py") if not f.name.startswith("test_")]
    files += [base/"thinkers"/"pisces"/name for name in ("step","subscriptions.jsonl")]
    files += [repo/"bin"/name for name in ("thinkers","traj")]
    if any(not f.is_file() or f.is_symlink() for f in files):
        raise ValueError("the controller and its dispatcher must be available")
    return digest({str(f.relative_to(repo)):seal(f) for f in sorted(files)})


def libraries():
    from importlib.metadata import version
    import platform
    return dict(python=platform.python_version(),machine=platform.machine(),
                packages={name:version(name) for name in (
                 "torch","transformers","tokenizers","llguidance","numpy","pillow","safetensors")})


def device_contract():
    from .middle_fit import seal
    return dict(wire=desktop_input.WIRE,device=digest(desktop_pointer.bundle(keyboard=True)),
                bridge=seal(Path(desktop_bridge.__file__)),protocol="one-shot+durable-prefix",
                graphic=True,seat="dedicated-confined",network="operator-only",
                automation=False,limits=list(desktop_input.permission_limits({})))


def cursor(db,seq=None):
    """The control stop itself is a neural event in the same durable chain."""
    from .trajectory import materialize
    row = db.execute("SELECT seq,kind,body FROM audit "+
            ("ORDER BY seq DESC LIMIT 1" if seq is None else "WHERE seq=?"),
            () if seq is None else (seq,)).fetchone()
    if not row or row[1]!="neural":
        raise ValueError("missing stop")
    entry = json.loads(row[2])
    op,r = json.loads(materialize(db,entry["payload"]))
    body = json.loads(r["content"])
    from . import activities as a
    if (op!="intake" or r["speaker"]!=a.CONTROL or body["kind"]!="stop" or
            body["pending"] is not None or entry["parent"]!=body["prior"]):
        raise ValueError("unsettled history")
    return dict(through=row[0],tail=digest(entry),epoch=body["epoch"],calls=entry["i"]+1)


@contextmanager
def sealed(root,*,pause=True):
    """Open only a checkpointed database. Never create a lock, WAL or socket."""
    private(root,directory=True)
    if pause:
        private(root/"PAUSE")
    if (any((root/f).exists() or (root/f).is_symlink() for f in
             ("control.sock","run/dispatcher.pid","run/pisces.wake_at")) or
            any((root/("control.sqlite3"+s)).exists() and
                (root/("control.sqlite3"+s)).stat().st_size for s in ("-wal","-journal"))):
        raise ValueError("running, scheduled or unchecked state")
    with ExitStack() as stack:
        for name in ("pisces.lock","audit-projection.lock","run/dispatcher.lock"):
            file = stack.enter_context(local(root,name).open("rb"))
            fcntl.flock(file,fcntl.LOCK_EX|fcntl.LOCK_NB)
        dbfile = private(root/"control.sqlite3")
        with closing(sqlite3.connect(dbfile.resolve().as_uri()+"?mode=ro&immutable=1",uri=True)) as db:
            db.execute("PRAGMA query_only=ON")
            yield db


def anchor(root,db):
    from .normal_review import projection
    from .middle_fit import seal,read
    return dict(stop=cursor(db),ledger=seal(private(root/"control.sqlite3")),
          trace=seal(private(root/"trajectory.id")),configuration=read(private(root/"neural.json")),
          resident=read(private(root/"resident.json")),projection=projection(db,root,account_repeats=True))


def bind_files(directory):
    from .middle_fit import seal
    private(directory,directory=True)
    return {f.relative_to(directory).as_posix():seal(private(f))
            for f in sorted(directory.rglob("*")) if f.is_file() and f!=directory/"release.json"}


def limits(plans=False):
    from .middle_transport import PROTOCOL
    return dict(thinking=4096,answer=1536,execution="cpu",accelerator=PROTOCOL if plans else False)


def package(directory,base,chain,commit,*,recovery,plans=False):
    """Seal the final pinned release once. Retain development failures too."""
    from . import middle_fit as fit,native_memory as native
    if (directory/"release.json").exists():
        raise FileExistsError("already packaged")
    files = bind_files(directory)
    admission = fit.read(local(directory,"decision.json"))
    service = chain[-1]
    model = fit.read(local(directory,service+"/manifest.json"))
    data = dict(format=FORMAT,history=base,commit=commit,code=implementation(),
                chain=list(chain),version=digest(model),matrix=model["matrix"],
                device=device_contract(),runtime=libraries(),limit=limits(plans),files=files,recovery=recovery,
                schema=dict(input=desktop_input.WIRE,episode=native.VERSION,
                            evidence="epistemic/1",neural=model["interface"],
                            cache="rebuild-only",history="owner/1"),
                qualified=admission.get("qualified") is True)
    if "implicit/manifest.json" in files:
        from . import decoding
        cfg = fit.read(local(directory,"implicit/manifest.json"))
        data["schema"].update(implicit=digest(cfg),expression=decoding.FREE.strip())
    fit.emit(directory/"release.json",data)
    return digest(data)


def study(directory,manifest,budget,lineage):
    """Check all supervised fields and the held report, without fitting.

    The private package holds only the teaching projections required here.
    Materialization does not open the controller, raw history or a model.
    """
    from . import middle_fit as fit,middle_review as review,learning_material
    def path(name):
        if name not in manifest["files"]:
            raise ValueError("unsealed study input")
        return local(directory,name)
    public = fit.rows(path("data/public.jsonl"),budget["public"])
    personal = fit.rows(path("data/personal.jsonl"),lineage["seal"])
    if digest([json.loads(s) for s in path("data/eligibility.jsonl").read_bytes().splitlines()])!=lineage["catalog"]:
        raise ValueError("changed historical eligibility")
    all_rows = public+personal
    train = {r["id"]:r for r in all_rows if r["split"]=="train"}
    if (len({r["id"] for r in all_rows})!=len(all_rows) or
            any(r["proof"]["target_seq"]>lineage["train_through"]
                for r in personal if r["split"]=="train")):
        raise ValueError("repeated example or data outside the training frontier")
    shared = {r["id"] for r in public}
    prior,checks = None,{}
    current = fit.seal(Path(fit.__file__))
    original = current
    if "evidence/trainer-original.py" in manifest["files"]:
        # A first-pass result still belongs to the exact trainer that
        # produced it. The archived source is hashed, never imported.
        original = fit.seal(path("evidence/trainer-original.py"))
    for stage in manifest["chain"]:
        model = fit.read(path(stage+"/manifest.json"))
        if stage=="correction":
            note = path("evidence/correction.json")
            reason = fit.read(note)
            if (model["diagnosis"]!=fit.seal(note) or reason["parent"]!=model["parent"]
                    or reason["budget"]!=model["budget"] or reason["trainer"]!=original
                    or reason["recipe"]!="full-personal-text-only"):
                raise ValueError("unidentified correction")
        if (model["trainer"]!=(current if stage=="correction" else original) or
                model["material"]!=fit.seal(Path(learning_material.__file__)) or
                model["seed"]!=budget["seed"] or
                model["through"]!=(lineage["train_through"] if model["personal"] else None)):
            raise ValueError("unbound source or training frontier")
        if prior:
            gate = path(stage+"/admission.json")
            check = fit.read(gate)
            if (fit.seal(gate)!=model["admission"] or not check["admit"]
                    or check["parent"]!=digest(prior) or check["next"]!=stage
                    or check["personal"]!=digest(lineage)
                    or any(model["initial"].get(k)!=v for k,v in prior["final"].items())):
                raise ValueError("training lineage broke")
        elif model["admission"] or model["master"] or model["personal"]:
            raise ValueError("personal material before public pretraining")
        if (model["master"]!=(stage=="joint" or bool(prior and prior["master"])) or
                any(model[f]!=manifest["files"][stage+"/"+f+".safetensors"]
                    for f in ("inference","optimizer"))):
            raise ValueError("unexpected optimization scope")
        seen,private = set(),set()
        cost = targets = 0
        schedule = fit.curriculum(public,personal if prior else [],budget["stages"][stage],
                                  random.Random(str(budget["seed"])+stage))
        lines = path(stage+"/steps.jsonl").read_bytes().splitlines()
        for i,line in enumerate(lines,1):
            step = json.loads(line)
            if (step["step"]!=i or len(step["samples"])!=budget["accumulate"] or
                    sum(r["cost"] for r in step["samples"])!=step["tokens"]):
                raise ValueError("unbalanced accumulated update")
            for sample in step["samples"]:
                key = sample["row"]
                row,full = next(schedule)
                closed = stage=="correction" and full and key not in shared
                if (key!=row["id"] or sample["full"]!=full or
                        (sample["bank"] is None)!=closed):
                    raise ValueError("unexpected curriculum or memory access")
                if key not in train or sample["evidence"]!=digest(train[key]["proof"]):
                    raise ValueError("nontraining or unsupported target")
                seen.add(key)
                if key not in shared:
                    private.add(key)
                cost += sample["cost"]
                targets += sample["supervised"]
            if step["cumulative"]!=cost:
                raise ValueError("inconsistent token budget")
        if (len(lines)!=model["steps"] or cost!=model["tokens"] or targets!=model["supervised"]
                or not seen-private or bool(private)!=bool(model["personal"])):
            raise ValueError("missing replay or mismatched charge")
        checks[stage] = dict(public=len(seen-private),personal=len(private),
                             steps=len(lines),tokens=cost,supervised=targets)
        prior = model
    for stage in ["origin",*manifest["chain"]]:
        for group in ("personal","public"):
            for ext in (".json",".jsonl"):
                path("evaluation/"+group+"-"+stage+ext)
    scores = review.acceptance(directory,directory/"evaluation",manifest["chain"],public,personal,budget)
    if digest(scores)!=digest(fit.read(path("acceptance.json"))):
        raise ValueError("unreproducible evaluation")
    return checks,scores


def compatible_weights(directory,item):
    from . import middle as mid,middle_fit as fit
    import torch
    from safetensors.torch import load_file
    key = "qwen.16."+mid.MATRIX
    model_file = local(directory,"inference.safetensors")
    opt_file = local(directory,"optimizer.safetensors")
    if (item["interface"]!=mid.VERSION or not item["master"] or
            fit.seal(model_file)!=item["inference"] or fit.seal(opt_file)!=item["optimizer"]
            or item["original"]==item["matrix"] or not item["changed"]):
        raise ValueError("missing cumulative matrix or optimizer")
    tensors,stats = load_file(model_file),load_file(opt_file)
    w = tensors.pop("service")
    master = stats.pop("master")
    if (w.shape!=(mid.WIDTH,9216) or w.dtype!=torch.bfloat16 or
            master.dtype!=torch.float32 or not torch.equal(master.bfloat16(),w)
            or mid.fingerprint(w)!=item["matrix"] or not torch.isfinite(master).all()):
        raise ValueError("wrong materialized matrix")
    model = mid.Middle()
    model.load_state_dict({k.removeprefix("reader."):v for k,v in tensors.items()})
    if not float(model.gate) or not torch.isfinite(model.gate):
        raise ValueError("inactive intervention")
    params = dict(model.named_parameters())
    params[key] = master
    for name,p in params.items():
        step = stats.pop(name+".step")
        if (int(step)!=item["optimizer_step"][name] or int(step)<=0 or
                mid.fingerprint(p)!=item["final"][name] or not torch.isfinite(p).all()):
            raise ValueError("changed publication state")
        for moment in ("exp_avg","exp_avg_sq"):
            value = stats.pop(name+"."+moment)
            if value.shape!=p.shape or value.dtype!=p.dtype or not torch.isfinite(value).all():
                raise ValueError("damaged AdamW state")
    if stats:
        raise ValueError("foreign optimizer state")


@dataclass(frozen=True)
class Profile:
    service: tuple
    version: str
    device: dict
    legacy: dict
    tokenizer: object
    thinking: int
    answer: int
    history: dict
    qualified: bool
    pin: str
    plans: bool = False

    def new_memory(self):
        if len(self.service)==2:
            return None
        from .associative import Memory
        folder,_,version = self.service
        return Memory.open(folder.parent/"implicit",version)


def verify(directory,pin,language,*,device=None,inspect=False):
    """Verify the manifest and all bound files before exposing any weights."""
    from . import middle_fit as fit,native_memory as native
    from tokenizers import Tokenizer
    directory = private(directory,directory=True)
    m = fit.read(local(directory,"release.json"))
    if (digest(m)!=pin or m["format"]!=FORMAT or m["code"]!=implementation()
            or m["runtime"]!=libraries() or m["device"]!=device_contract()
            or m["schema"]["episode"]!=native.VERSION
            or m["limit"] not in (limits(),limits(True))):
        raise ValueError("unexpected code, schema, budget or device contract")
    for name,expected in m["files"].items():
        if fit.seal(local(directory,name))!=expected:
            raise ValueError("damaged package member")
    def checked(name):
        if name not in m["files"]:
            raise ValueError("unbound package metadata")
        return fit.read(local(directory,name))
    decision = checked("decision.json")
    budget = checked("budget.json")
    lineage = checked("lineage.json")
    history = m["history"]
    if (budget["frontier"]!=history["stop"]["through"] or
            history["configuration"]["backbone"]!=budget["backbone"] or
            history["resident"]["grade"] not in ("trial","promoted") or
            not 0<lineage["train_through"]<lineage["dev_through"]<=lineage["retained_through"]
               <=lineage["history"] or lineage["history"]!=budget["frontier"]):
        raise ValueError("wrong personal or temporal boundary")
    chain = m["chain"]
    required = ["public","personal","joint"]
    if chain not in (required,required+["correction"]):
        raise ValueError("incomplete or duplicate training lineage")
    previous = None
    steps = tokens = wall = 0
    for name in chain:
        item = checked(name+"/manifest.json")
        if (item["stage"]!=name or item["budget"]!=m["files"]["budget.json"] or
                item["parent"]!=previous or item["original"]!=budget["original"] or
                item["public"]!=budget["public"] or
                name!="public" and item["personal"]!=digest(lineage) or
                item["log"]!=m["files"][name+"/steps.jsonl"] or
                item["settings"]!=budget["stages"][name] or item["steps"]!=item["settings"]["steps"]):
            raise ValueError("incompatible study or missing parent")
        steps += item["steps"]
        tokens += item["tokens"]
        wall += item["runtime_s"]
        if item["usd"] or item["gpu_s"] or item["model"]["switch_s"]>budget["service_switch_s"]:
            raise ValueError("unapproved training resources")
        previous = digest(item)
    if (steps>budget["max_steps"] or tokens>budget["training_tokens"] or
            wall>budget["training_wall_s"] or item["disk_bytes"]>budget["training_disk_bytes"]
            or previous!=m["version"] or item["matrix"]!=m["matrix"]
            or fit.encoder_identity(language,item["model"])!=item["model"]["encoder"]):
        raise ValueError("resource or model mismatch")
    if (decision["version"]!=previous or decision["qualified"]!=m["qualified"] or
            m["qualified"]!=all(decision["gates"].get("G"+str(j))=="通过" for j in range(7)) or
            not inspect and not m["qualified"]):
        raise ValueError("unqualified release cannot be selected")
    checks,scores = study(directory,m,budget,lineage)
    if ((decision["gates"]["G5"]=="通过")!=scores["pretrained"] or
            (decision["gates"]["G6"]=="通过")!=scores["consolidated"] or
            decision["study"]!=checks):
        raise ValueError("inconsistent evidence for admission")
    model = directory/chain[-1]
    compatible_weights(model,item)
    legacy = checked("legacy.json")
    if legacy["through"]!=budget["frontier"]:
        raise ValueError("unbound legacy text")
    service = (model,previous)
    if "implicit" in m["schema"] or "implicit/manifest.json" in m["files"]:
        from . import associative,decoding
        version = digest(checked("implicit/manifest.json"))
        if m["schema"].get("implicit")!=version or m["schema"].get("expression")!=decoding.FREE.strip():
            raise ValueError("association version or output profile changed")
        associative.verify_study(directory/"implicit",version,m,m["files"]["legacy.json"])
        service += (version,)
    return Profile(service,previous,device or {},legacy,
                   Tokenizer.from_file(str(language/"tokenizer.json")),
                   m["limit"]["thinking"],m["limit"]["answer"],history,m["qualified"],pin,
                   plans=m["limit"]==limits(True))


def binding(root):
    data = json.loads(private(root/MARK).read_bytes())
    if (data["format"]!=FORMAT or not Path(data["path"]).is_absolute() or
            data["seal"]!=digest({k:v for k,v in data.items() if k!="seal"})):
        raise ValueError("invalid active publication")
    return data


def preflight(root,options,language):
    """Reject a wrong device or version before opening a new ledger epoch."""
    endpoint = getattr(options,"middle_service",None)
    if not (root/MARK).exists() and not (root/MARK).is_symlink():
        if endpoint:
            raise ValueError("the numerical accelerator requires a selected release")
        return None
    marker = binding(root)
    if (not options.runtime_live or not options.desktop_input or not options.bridge
            or options.device!="cpu" or options.accelerator or
            marker["device"]!=desktop_bridge.verify(options.bridge)):
        raise ValueError("N04 needs the selected dedicated input endpoint and local math owner")
    profile = verify(Path(marker["path"]),marker["pin"],language,device=marker["device"])
    if endpoint:
        from . import accelerator
        if not profile.plans:
            raise ValueError("this publication is local only")
        private(Path(endpoint).parent,directory=True)
        accelerator.enabled(endpoint)  # absence permits local computation
    return profile


def active(root,language,log,profile=None):
    marker = binding(root)
    profile = profile or verify(Path(marker["path"]),marker["pin"],language,device=marker["device"])
    h = profile.history
    if (marker["frontier"]!=digest(h) or cursor(log.db,h["stop"]["through"])!=h["stop"] or
            json.loads((root/"resident.json").read_bytes())!=h["resident"] or
            json.loads((root/"neural.json").read_bytes())!=h["configuration"] or
            marker["pin"]!=profile.pin or marker["model"]!=profile.version
            or profile.device!=marker["device"]):
        raise ValueError("not a continuation of this account")
    return profile


def save_marker(root,entry):
    from .intent import write_private
    target = root/MARK
    if target.exists() or target.is_symlink():
        raise FileExistsError("an N04 release is already selected")
    write_private(target,dict(entry,seal=digest(entry)))
    sync(root)


def sync(root):
    fd = os.open(root,os.O_DIRECTORY|os.O_NOFOLLOW)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def checkpoint(state):
    """Check legal reconstruction while stopped, without requesting a plan.

    Do not mark anything as presented. The next actual capture, time and
    owner-provided grants do not exist at this boundary. In particular no
    previous screenshot or focus is certified as the future desktop.
    """
    from . import ordinary,working_memory as wm,theory_graph,proposal_format
    if not state.inspection or not state.paused() or state.active or state.order:
        raise ValueError("the cognitive cut must remain inactive")
    before = state.log.calls,state.log.history.version,state.log.tail
    snap = wm.snapshot(state,dict(kinds=[],refs=[],earliest=None,merged=0))
    key = state.activities.current
    snap.update(middle=state.profile.version,unfinished=state.activities.unfinished(key))
    implicit = state.reasoning.implicit
    if implicit:
        snap["implicit"] = implicit.version
    work = ordinary.Work("stopped-check",snap)
    state.resident.perspective(work,middle=True)
    theory_graph.present(state.log,state.theories,state.resident,snap)
    work.text = wm.prompt(snap,[])
    tok = state.profile.tokenizer
    config = wm.resume(state.log,state.reasoning,work,state.profile.version,tok)
    episode = config["episode"]
    if (before!=(state.log.calls,state.log.history.version,state.log.tail) or
            key!=episode["activity"] or episode["open_effects"] or not config["records"] or
            episode["parent"]!=state.reasoning.episode(key).latest or
            not config["posterior"] or not config["local"] or not snap["desktop_input"] or
            snap.get("confirmation") or snap.get("prospect")):
        raise ValueError("inconsistent stopped cognitive cut")
    return dict(strategy=episode["strategy"],parent=episode["parent"],
                provenance=digest(snap["unfinished"]),backbone=snap["model"],
                writer=config["version"],items=len(config["records"]),
                independent=[z["role"] for z in config["records"]],
                pending_ranges=sum(p["kind"]=="delta" for p in config["spans"]),
                reserve_tokens=len(tok.encode(work.text,add_special_tokens=False).ids),
                syntax=proposal_format.binding(proposal_format.build(snap)),
                implicit=(dict(version=implicit.version,indexed=len(implicit.fragments),
                           online=len(implicit.online),missing_batch=len(implicit.missing(state.log.history,snap)),
                           recalled=len(snap.get("recalled",{}).get("sources",()))-1 if snap.get("recalled") else 0)
                           if implicit else None),
                pictures=0,presented=0,plans=0,dispatched=0)


def same_weights(previous,proposed):
    """Only add a plan transport. The model, studies, seat and anchor stay fixed."""
    def invariant(obj):
        data = {k:v for k,v in obj.items() if k not in ("code","commit","limit","files")}
        data["files"] = {k:v for k,v in obj["files"].items() if k!="source.tar.zst"}
        return data
    if (previous["limit"]!=limits() or proposed["limit"]!=limits(True)
            or not proposed["qualified"] or invariant(previous)!=invariant(proposed)
            or not all(v["files"].get("source.tar.zst") for v in (previous,proposed))):
        raise ValueError("not a same-weights accelerator handover")


def continuation(db,current,prior,candidate,device):
    """A later stop must extend exactly the original training frontier."""
    base = candidate.history
    if (prior["frontier"]!=digest(base) or prior["model"]!=candidate.version
            or prior["device"]!=device or candidate.device!=device
            or current["stop"]["through"]<=base["stop"]["through"]
            or current["stop"]["epoch"]<=base["stop"]["epoch"]
            or cursor(db,base["stop"]["through"])!=base["stop"]
            or any(current[k]!=base[k] for k in ("trace","resident","configuration"))):
        raise ValueError("not the same stopped history")


def replace_marker(root,prior,entry):
    """Compare and replace only under sealed(). No ledger writes or boot."""
    from .intent import write_private
    target = root/MARK
    private(root/"PAUSE")
    if binding(root)!=prior:
        raise ValueError("publication changed")
    staging = root/(MARK+".next")
    write_private(staging,dict(entry,seal=digest(entry)))
    os.replace(staging,target)
    sync(root)


def inspect(root,directory,pin,*,bridge=None,operation="check",previous=None):
    """Read-only takeover. A separate explicit select can install the pointer."""
    from . import ordinary
    start = time.monotonic()
    transfer = operation=="transfer"
    if operation not in ("check","select","revert","transfer") or bool(previous)!=transfer:
        raise ValueError("unrecognised release operation")
    with sealed(root) as db:
        current = anchor(root,db)
        if db.execute("PRAGMA quick_check").fetchone()[0]!="ok":
            raise ValueError("damaged owner database")
        prior = binding(root) if (root/MARK).exists() or (root/MARK).is_symlink() else None
        if transfer:
            from .middle_fit import read
            if (not prior or previous!=prior["pin"] or not bridge or pin==previous):
                raise ValueError("wrong starting publication")
            old = read(local(private(Path(prior["path"]),directory=True),"release.json"))
            if digest(old)!=previous:
                raise ValueError("the active publication has changed")
            same_weights(old,read(local(private(directory,directory=True),"release.json")))
        elif prior and (prior["frontier"]!=digest(current) or prior["pin"]!=pin or
                      prior["path"]!=str(directory.resolve())):
            raise ValueError("different release or advanced history")
        if operation=="revert":
            # An operator must be able to cancel a staging even when the new
            # weights are missing. Never rewind a later life to do so.
            if not prior:
                raise ValueError("nothing selected")
            (root/MARK).unlink()
            sync(root)
            return dict(reverted=pin,paused=True,started=False,dispatched=0,stop=current["stop"])
        paths = ordinary.configure(root,None)
        device = desktop_bridge.verify(bridge) if bridge else (prior["device"] if prior else {})
        candidate = verify(directory,pin,paths[1],device=device,inspect=operation=="check")
        if transfer:
            continuation(db,current,prior,candidate,device)
        elif current!=candidate.history:
            raise ValueError("state advanced or wrong archive; never roll back a later life")
        options = SimpleNamespace(device="cpu",runtime_live=True,desktop_input=True,
                                desktop_pointer=True,bridge=bridge,effort=0,accelerator=None)
        controller = SimpleNamespace(ledger=SimpleNamespace(db=db,epoch=current["stop"]["epoch"]),
                                     state=root,options=options,stop=True)
        state = ordinary.Brain(controller,paths,restore_only=candidate)
        episode = state.reasoning.episode(state.activities.current)
        if (not state.paused() or state.running or state.active or state.order or state.interrupted
                or state.log.tail!=current["stop"]["tail"] or state.reasoning.open
                or any(z.in_flight for z in state.reasoning.episodes.values())
                or state.log.calls!=current["stop"]["calls"] or not state.activities.get()):
            raise ValueError("not an idle continuation")
        cold = checkpoint(state)
        entry = dict(format=FORMAT,pin=pin,model=candidate.version,frontier=digest(candidate.history),
                     path=str(directory.resolve()),device=device)
        if transfer:
            if cursor(db)!=current["stop"] or not candidate.plans or not candidate.qualified:
                raise ValueError("wrong handover boundary")
            entry.update(previous=previous,transferred=current["stop"])
            replace_marker(root,prior,entry)
        elif operation=="select":
            if not bridge or not candidate.qualified:
                raise ValueError("a qualified release and pinned bridge are required")
            private(root/"PAUSE")
            save_marker(root,entry)
        selected = (root/MARK).exists()
        if selected:
            if binding(root)["pin"]!=pin:
                raise ValueError("another release selected")
            active(root,paths[1],state.log,candidate)
        result = dict(release=pin,selected=selected,qualified=candidate.qualified,checkpoint=cold,
              paused=True,started=False,dispatched=0,stop=current["stop"],projection=current["projection"],
              records=state.log.history.version,state=state.resident.status(),device_pinned=bool(device),
              device_checked=bool(bridge),
              visual=state.eye.counters,perception=dict(state.percepts.counters),
              activities=len(state.activities.states),activity=episode.key,
              outstanding=sorted(episode.work),parent=episode.latest,carry=episode.thought and episode.thought.mode,
              cost=dict(episode.cost),lifetime=dict(state.reasoning.total),
              claims=len(state.theories.knowledge.claims),pending=len(state.reasoning.pending),
              unissued_intent=bool(state.intent),receipts=dict(state.returns),
              elapsed_s=round(time.monotonic()-start,3))
        if cursor(db)!=current["stop"] or not (root/"PAUSE").is_file():
            raise ValueError("handover frontier changed")
        return result
