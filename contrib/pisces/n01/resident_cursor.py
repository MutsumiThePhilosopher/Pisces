"""Commit a read-only numerical projection of the one ordinary Journal.

The version package contains an immutable, attested prefix. Only tail
transitions need a live encoder at startup. Parameter replacement reuses
the received inputs on the owner, never a previous model's latent values.
No function in this module can reserve or send an operation.
"""
from dataclasses import asdict
from hashlib import sha256
import json
import os
from pathlib import Path
import time

import torch
from safetensors.torch import load_file,save

from . import activities as a,daily_adapter as wire,experience_fit as fit
from . import experience_state as es,experience_rows as rows,episode_code
from .actual_trace import Trace,blocks,effect_input
from . import experience_context as cx
from .conjecture import canonical,digest
from .frozen_tail import Tail
from .trajectory import materialize,stamp
from .state_link import normalize


REVISION = "experience-reader/1"
MARK = "resident.json"


def checked(path,seal=None):
    if path.is_symlink() or not path.is_file() or path.stat().st_mode&0o077:
        raise ValueError("private, regular state input required")
    h = sha256()
    with path.open("rb") as f:
        for part in iter(lambda:f.read(1048576),b""):
            h.update(part)
    if seal and h.hexdigest()!=seal:
        raise ValueError("changed state input")
    return h.hexdigest()


def asset(root,name):
    if type(name)!=str or Path(name).name!=name or not name.endswith(".safetensors"):
        raise ValueError("a local immutable tensor package is required")
    return root/name


def field_id(v):
    return sha256(v.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes()).hexdigest()


def seal(state):
    return digest([field_id(v) for v in state])


def prefix(trace,meta):
    if (meta["language"]!=trace.header["revision"] or meta["world"]!=trace.header["world"]
            or meta["through"]>trace.header["through"]
            or meta["trace"]!=digest([(e["uid"],e["payload"]) for e in trace.events
                                       if e["seq"]<=meta["through"]])):
        raise ValueError("wrong learning ancestry")


def checkpoint(directory,trace_name,bank_name,weights_name,output,grade="trial"):
    """Build *outside* the controller from a verified immutable prefix."""
    path = asset(directory,weights_name)
    model,meta,revision = fit.restore(path)
    trace = Trace.read(asset(directory,trace_name))
    bank = episode_code.Bank.read(asset(directory,bank_name))
    prefix(trace,meta)
    if grade not in ("trial","promoted"):
        raise ValueError("invalid publication level")
    enc = rows.Encoder()
    events,inputs = rows.examples(trace,bank,encoder=enc)
    if trace.header["calls"]<=0 or enc.open:
        raise ValueError("choose a settled base before the new boundary")
    recall = cx.Resolved()
    augmented = recall.encode(events,inputs)
    with torch.no_grad():
        state = fit.detach(fit.evolve(model,augmented if meta.get("episodic") else inputs))
    binding = dict(format=REVISION,language=meta["language"],world=meta["world"],
                   through=trace.header["through"],calls=trace.header["calls"],
                   tail=trace.header["tail"],source=trace_name,bank=bank_name,model=weights_name,
                   weights=revision,steps=len(events),last=events[-1].uid,
                   encoder=enc.history(),numeric=seal(state),recall=recall.description(),
                   upstream={n:checked(asset(directory,n)) for n in (trace_name,bank_name)})
    content = {"state."+k:v.contiguous().clone() for k,v in state._asdict().items()}
    content.update({"input."+k:v.contiguous().clone() for k,v in enc.items.items()})
    content.update({"recall."+k:v.contiguous().clone() for k,v in recall.snapshot().items()})
    content["meta"] = torch.tensor(list(canonical(binding).encode()),dtype=torch.uint8)
    target = asset(directory,output)
    with target.open("xb") as f:
        f.write(save(content))
    return dict(format=REVISION,checkpoint=output,seal=checked(target),grade=grade)


def choose(root,entry):
    """Select an immutable bundle atomically, without starting a process."""
    published = root/MARK
    if root.stat().st_mode&0o077 or published.is_symlink():
        raise PermissionError("invalid profile for release")
    temp = root/(".candidate-"+str(os.getpid())+"-"+str(stamp()))
    fd = os.open(temp,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
    with os.fdopen(fd,"w") as f:
        f.write(canonical(entry))
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp,published)


def envelope(root):
    marker = root/MARK
    if not marker.exists():
        return None
    checked(marker)
    return json.loads(marker.read_bytes())


class Publication:
    def __init__(self,directory,entry,language,world):
        if directory.is_symlink() or directory.stat().st_mode&0o077:
            raise PermissionError("not a private release directory")
        if entry.get("format")!=REVISION or entry["grade"] not in ("trial","promoted"):
            raise ValueError("wrong release contract")
        path = asset(directory,entry["checkpoint"])
        checked(path,entry["seal"])
        data = load_file(str(path))
        b = json.loads(data.pop("meta").numpy().tobytes())
        if b["format"]!=REVISION or b["language"]!=language or b["world"]!=world:
            raise ValueError("incompatible world or language")
        for name,checksum in b["upstream"].items():
            checked(asset(directory,name),checksum)
        self.model,self.meta,self.version = fit.restore(asset(directory,b["model"]),b["weights"])
        factory = cx.Posterior if self.meta.get("episodic") else es.Posterior
        self.initial = factory(*(data["state."+k] for k in factory._fields))
        self.resolved = {k[7:]:v for k,v in data.items() if k.startswith("recall.")}
        self.inputs = {k[6:]:v for k,v in data.items() if k.startswith("input.")}
        if b["numeric"]!=seal(self.initial) or self.meta["world"]!=world or self.meta["language"]!=language:
            raise ValueError("damaged posterior")
        self.binding,self.entry = b,entry

    def anchor(self,db):
        n = self.binding["through"]
        row = db.execute("SELECT body FROM audit WHERE seq=? AND kind='neural'",(n,)).fetchone()
        if not row or digest(json.loads(row[0]))!=self.binding["tail"]:
            raise ValueError("base does not belong to this history")


def result_of(outcome):
    """The device and its timing are measured here. A goal needs other evidence."""
    start,stop = outcome.get("actual_start"),outcome.get("actual_end")
    status = outcome["status"]
    full = bool(start and stop and stop>=start and status in ("confirmed","failed"))
    return dict(device=(status=="confirmed") if full else None,
                seconds=(stop-start)/1.e6 if full else None,
                environment=None,goal=None,cause=None)


def follow(event,old,receipt,view,*,single):
    """Score only a comparable post-action observation with one bound receipt."""
    forecast = receipt["expected"]
    delta = view.time-event.at/1.e6
    measured = receipt["measured"]
    usable = bool(single and old and old.uid==forecast["view"] and
                  measured["device"] and not event.pending and
                  old.time<=forecast["at"]/1.e6<=event.at/1.e6 and
                  view.match(old) and 8.<=delta<=12. and
                  view.time>receipt["actual_end"]/1.e6)
    return dict(receipt="receipt:"+receipt["effect"],forecast=receipt["prediction"],
                prior=forecast["view"],result=view.uid,p=forecast["change"],
                seconds=delta,comparable=usable,
                environment=view.compare(old) if usable else None,goal=None,cause=None)


class Recollection:
    """Address actual episodes with the shared learned semantic projection.

    The current turn's state supplies the query. The cache is only a view
    of sealed writes. No topic lexicon, rule ranking, or inferred identity.
    """
    def __init__(self,release,directory):
        bank = episode_code.Bank.read(asset(directory,release.binding["bank"]))
        self.model = release.model
        self.ids = list(bank.index)
        self.vectors = self.code(bank.values["content"][:,-1])
        self.last = None

    @torch.no_grad()
    def code(self,content):
        z = self.model.write(self.model.basis("speech",normalize(content.float())))
        return torch.nn.functional.normalize(z.float(),dim=-1)

    def add(self,pair):
        event,x = pair
        if not bool(x.known[0]):
            return
        self.last = event.uid
        self.ids.append(event.uid)
        self.vectors = torch.cat((self.vectors,self.code(x.content[:,-1])),0)

    @torch.no_grad()
    def retrieve(self,reference,history,now,exclude,limit=3):
        if not reference.any() or not self.ids:
            return []
        scores = self.vectors@self.code(reference[-1])
        kept = []
        for j in scores.argsort(descending=True).tolist():
            uid = self.ids[j]
            if uid in exclude or uid==self.last:
                continue
            r = history.available(uid,now)
            if r is None or r.happened>now:
                continue
            if r.speaker not in (a.ACTOR,a.INNER,a.REPORT):
                continue
            data = json.loads(r.content)
            if r.speaker!=a.REPORT and not any(data["request"].get(k)
                    for k in ("idea","question","finding","goal","tool","concept","bridge")):
                continue
            if not all(history.available(u,now) for u in data.get("refs",())):
                continue
            kept.append((uid,round(float(scores[j]),5)))
            if len(kept)==limit:
                break
        return kept


class Cursor:
    """Single numerical projection of the accepted chronological transitions."""
    def __init__(self,root,language,world,revision,db):
        self.root,self.language,self.world,self.revision = root,language,world,revision
        self.directory = root.parent/"consolidation"
        self.release = Publication(self.directory,envelope(root),revision,world)
        self.release.anchor(db)
        self.tail = Tail.load(language,revision)
        self.changed = self.error = None
        self.checked_at = 0.
        self.meaning = self.semantic_reader(self.release,db)
        self.reset()

    def semantic_reader(self,release,db):
        if not release.entry.get("semantics"):
            return None
        from .semantic_read import Reader
        return Reader(self.directory,release,db)

    def reset(self):
        if self.meaning:
            self.meaning.reset()
        b = self.release.binding
        self.episodes = Recollection(self.release,self.directory)
        self.recall = cx.Resolved()
        self.recall.load(b["recall"],self.release.resolved)
        self.enc = rows.Encoder()
        self.enc.recover(b["encoder"],self.release.inputs)
        self.state = self.release.initial
        self.current = b["last"]
        self.count = b["steps"]
        self.chain = b["tail"]
        self.through = b["through"]
        self.tail_rows = []
        self.banned = set()
        self.invalidated = set()
        self.generation = 0
        self.baseline = self.settled = self.background = None
        self.intervention = False
        self.attempt = self.after = self.last_effect = None
        self.proofs = []

    def status(self):
        semantic = self.meaning
        extra = (dict(semantics=dict(seal=semantic.seal,grade=semantic.grade,
                      support=len(semantic.memory.ids),measured=len(semantic.measured)))
                 if semantic else {})
        return dict(version=self.release.version,grade=self.release.entry["grade"],**extra,
                    sequence=self.through,steps=self.count,source=self.current,
                    content=self.chain,numeric=seal(self.state),generation=self.generation,
                    excluded=len(self.banned),contested=len(self.invalidated))

    @torch.no_grad()
    def state_for(self,release,exclude):
        if exclude:
            b = release.binding
            trace = Trace.read(asset(self.directory,b["source"]))
            bank = episode_code.Bank.read(asset(self.directory,b["bank"]))
            prefix(trace,release.meta)
            events,x = rows.examples(trace,bank,skip=exclude)
            if release.meta.get("episodic"):
                x = release.model.contextualise(events,x)
            state = fit.detach(fit.evolve(release.model,x))
        else:
            state = release.initial
        memory = cx.Resolved()
        memory.load(release.binding["recall"],release.resolved)
        for j in range(0,len(self.tail_rows),128):
            part = self.tail_rows[j:j+128]
            x = rows.group([v for _,v in part])
            if release.meta.get("episodic"):
                x = memory.encode([e for e,_ in part],x)
            if exclude:
                keep = torch.tensor([e.uid not in exclude for e,_ in part])
                x = x._replace(known=x.known&keep)
            state = fit.detach(release.model.advance(x,state))
        return state

    def readout(self,log):
        """Switch only between turns and only to a compatible, rebuilt state."""
        if time.monotonic()<self.checked_at:
            return None
        self.checked_at = time.monotonic()+3.
        entry = envelope(self.root)
        if entry==self.release.entry or entry==self.error:
            return None
        try:
            new = Publication(self.directory,entry,self.revision,self.world)
            new.anchor(log.db)
            for key in ("tail","through","upstream","steps"):
                if new.binding[key]!=self.release.binding[key]:
                    raise ValueError("changed base requires a prepared migration")
            rebuilt = (self.state if new.version==self.release.version else
                       self.state_for(new,self.banned))
            episodes = self.episodes
            if new.version!=self.release.version:
                episodes = Recollection(new,self.directory)
                for pair in self.tail_rows:
                    episodes.add(pair)
            meaning = self.semantic_reader(new,log.db)
            if meaning:
                meaning.restore_tail(log.db,new.binding["through"])
            if not all(torch.isfinite(v).all() for v in rebuilt):
                raise ValueError("non-finite new state")
        except (OSError,ValueError,KeyError,TypeError,RuntimeError) as exc:
            self.error = entry
            return dict(category="rejected",error=type(exc).__name__,kept=self.release.version)
        before = self.status()
        self.release,self.state,self.episodes,self.meaning = new,rebuilt,episodes,meaning
        self.invalidated = self.banned.intersection(new.meta["evidence"])
        self.background = self.settled = self.baseline = self.last_effect = None
        self.generation += 1
        self.error = None
        return dict(category="transition",before=before,after=self.status())

    @torch.no_grad()
    def predict(self,*,tool=None,args=None,refs=(),permitted=None):
        model = self.release.model
        action = es.action(tool,args,references=refs,permitted=permitted,available=not self.enc.open)
        params = model.predict(self.state,torch.tensor([action]))
        p = params[0,0].sigmoid()
        result = dict(estimate="raster-change/10s",device=None,delay=None,
                      support=None,after_s=10.,evidence=list(refs))
        if tool:
            support = self.release.meta["support"].get(tool,0)
            result.update(device=float(params[0,2].sigmoid()),
                          delay=max(0.,float(params[0,1].clamp(max=16).expm1())),support=support)
        else:
            logits,_ = model.answer(self.tail,self.state)
            p = fit.combine(params,logits)[0]
            result["language"] = float(logits.softmax(-1)[0,1])
        result.update(p=float(p),uncertainty=float(p*(1-p)),
                      as_of=self.status(),scene=self.enc.past[-1].uid,at=stamp(),
                      command=digest([tool,args,action]),request=tool)
        return result

    def perspective(self,work,*,middle=False):
        origin = self.status()
        if middle:
            from .experience_contract import local_pair
            work.local = local_pair(self.tail_rows[-1][1]) if self.tail_rows else None
            work.posterior = self.state.latent[-1].detach().cpu().tolist()
            work.snapshot["resident"] = origin
        else:
            with torch.no_grad():
                k,v = self.release.model.coefficients(self.state)
                packet = wire.packet(k[0],v[0],self.release.version,digest(origin))
            work.neural = packet
            work.snapshot["resident"] = dict(origin,read=packet["seal"])
        work.snapshot["outlook"] = self.background
        work.snapshot["outcome"] = self.settled
        work.snapshot["post_action"] = self.last_effect
        if self.invalidated:
            work.snapshot["contested"] = dict(version=self.release.version,
                  inputs=sorted(self.invalidated),scope="training provenance, no exact unlearning")

    def rebuild(self,log,withdrawn):
        if not withdrawn:
            return
        if self.meaning:
            self.meaning.revise()
        self.attempt = self.after = None
        self.banned.update(withdrawn)
        # Re-impute the current state from the *same* sequence, preserving
        # measurement and operation history even for a corrected statement.
        self.state = self.state_for(self.release,self.banned)
        self.invalidated = self.banned.intersection(self.release.meta["evidence"])
        self.generation += 1
        self.background = self.settled = self.baseline = self.last_effect = None

    @torch.no_grad()
    def accept(self,record,x,*,live):
        if record is None:
            return
        e,batch = record
        x_input = self.recall.encode([e],batch)
        next_state = self.release.model.advance(x_input if self.release.meta.get("episodic") else batch,
                                                self.state)
        if not all(v.isfinite().all() for v in next_state):
            raise ValueError("invalid state transition")
        self.state = next_state
        self.tail_rows.append(record)
        self.episodes.add(record)
        self.current = e.uid
        self.through = e.seq
        self.count += 1
        self.chain = digest([self.chain,e.seq,e.uid,x])
        if e.role==a.ACTOR:
            self.attempt = [e,self.enc.past[-1] if self.enc.past else None,
                            not self.intervention,None]
            self.background = self.last_effect = None
            self.intervention = True
        if e.role==es.SCENE:
            self.settled = self.after = None
            if self.attempt and self.attempt[3] is not None:
                actor,before,single,receipt = self.attempt
                self.last_effect = self.after = follow(actor,before,receipt,e.frame,single=single)
            self.attempt = None
            if self.baseline is not None:
                forecast,old = self.baseline
                matched = e.frame.match(old) and 8.<=e.frame.time-forecast["at"]/1.e6<=12.
                if matched and not self.intervention and not e.pending:
                    self.settled = dict(forecast=digest(forecast),source=old.uid,result=e.uid,
                                        probability=forecast["p"],different=e.frame.compare(old))
            self.baseline = self.background = None
            self.intervention = e.pending
            if live and e.frame.covered and not (e.frame.recorded or e.pending):
                self.background = self.predict()
                self.baseline = self.background,e.frame

    def consume(self,log,seq,event,call,*,live=False):
        """Called only after Journal has verified and committed a transition."""
        if seq<=self.release.binding["through"] or call[0]!="intake":
            return
        rec = call[1]
        if self.meaning:
            self.meaning.consume(log.db,seq,event,rec)
        k,source = rec["uid"],rec["speaker"]
        at = event["when"]
        row = None
        if source=="sensory-inference/1":
            info = json.loads(rec["content"])
            source_id = info["uid"]
            scene_ref = "scene:"+source_id
            if log.history.read(scene_ref):
                scene = log.read(scene_ref)
                actual = log.read("vitals:"+source_id)
                fields = blocks(log.session.owner.current)
                row = self.enc.observe(seq,at,scene,log.read(source_id),actual,fields)
        elif source in (a.INNER,a.ACTOR,a.REPORT):
            item = json.loads(rec["content"])
            semantic = version = None
            if item.get("semantic_ref") and item["kind"]!="no_change":
                envelope = json.loads(materialize(log.db,item["semantic_ref"]))
                if envelope.get("write"):
                    semantic = wire.decode_write(envelope["write"])
                    version = envelope["version"]
            if (source==a.REPORT and self.attempt and item.get("expected")
                    and item["order"]==self.attempt[0].uid):
                self.attempt[3] = item
            row = self.enc.accept(seq,at,k,source,effect_input(source,item),semantic,version)
        self.accept(row,event["payload"],live=live)
        if rec.get("cuts"):
            affected = withdrawn(log.history,rec["cuts"],at)
            self.rebuild(log,affected)


def withdrawn(history,cuts,at):
    """Mask a pooled write if any of its sources were retired.

    Independent explicit readings, proposals, effects, receipt timing and
    original evidence all survive. This is not exact parameter unlearning.
    """
    origins = {c["origin"] for c in cuts if c.get("from_time") is None or c["from_time"]<=at}
    if not origins:
        return set()
    result = set()
    for r in history.events:
        if r.speaker in (a.ACTOR,a.INNER):
            data = json.loads(r.content)
            if not (origins.isdisjoint(history.lineage[r.uid]) and all(
                    origins.isdisjoint(history.lineage.get(x,())) for x in
                    (*data.get("refs",()),*data.get("premises",())))):
                result.add(r.uid)
        elif r.speaker=="epistemic/1" and not origins.isdisjoint(history.lineage[r.uid]):
            result.add(json.loads(r.content)["author"])
        elif (r.kind=="derived" and r.speaker in ("personal-reading/1","theory-graph/1")
              and not origins.isdisjoint(history.lineage[r.uid])):
            item = json.loads(r.content)
            result.add(item["author"] if r.speaker=="personal-reading/1" else item["provenance"])
    return result
