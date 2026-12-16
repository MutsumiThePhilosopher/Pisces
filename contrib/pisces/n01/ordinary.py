"""Neural owner of the ordinary Pisces controller, within the existing Headlong profile.

One writer processes actual sensor packets, deliberations, tool returns and
clock breaks. No fallback to scripted cognition. A separate math process
may transform observations. It cannot grant or dispatch an action.
"""
from collections import Counter,deque
from dataclasses import dataclass,field
import json
from pathlib import Path
import time

import torch

from . import accelerator,activities as a,backbone,inheritance,neural_worker as worker,regulation
from . import operations,physiology,pointer,sensory,visual_memory as visuals,weights,witnesses,world_fit
from . import working_memory as workspace,theory_graph,av_focus,av_interests,decoding
from . import av_coverage,av_state,av_recall,av_consequence,av_outcomes,reappraisal
from .basis import Cut
from .conjecture import canonical,digest
from .trajectory import Journal,attachment,stamp,transaction


MODEL = "n02"
# Historical readers still need the pre-handover record versions.
SPEAKER = "neural-deliberation/1"
OUTCOME = "neural-receipt/1"
ENTRY = "daily-owner/2"


@dataclass
class Work:
    uid: str
    snapshot: dict
    attention: dict|None = None
    frames: list = field(default_factory=list)
    codes: list = field(default_factory=list)
    labels: list = field(default_factory=list)
    text: str = ""
    stage: str = ""
    asked: int = 0
    cancelled: str|None = None
    cancel_at: float|None = None
    neural: dict|None = None
    semantic: str|None = None
    outlook: object|None = None
    samples: list = field(default_factory=list)
    prefill: dict|None = None
    local: list|None = None
    posterior: list|None = None
    middle: dict|None = None
    binding: str|None = None
    conditioned: dict|None = None
    passages: list|None = None


def verify_assets(root):
    path = Path(root).resolve(strict=True)
    language = path/"large"
    world = path/"cue-focus-a.safetensors"
    if not world.is_file() or world.is_symlink() or not language.is_dir():
        raise ValueError("a world checkpoint and a frozen local backbone are required")
    metadata = json.loads((language/"upstream.json").read_bytes())
    for name,length,_,_ in weights.listing("4B",metadata):
        entry = language/name
        if entry.resolve().parent!=language.resolve() or entry.stat().st_size!=length:
            raise ValueError("missing or redirected local language asset")
    return world,language,weights.REVISIONS["4B"][0]


def configure(root,assets):
    """Bind a state to one local model family once. Reopening never downgrades it."""
    config = root/"neural.json"
    if config.exists():
        if config.is_symlink() or config.stat().st_mode&0o077:
            raise ValueError("invalid Pisces configuration")
        pinned = json.loads(config.read_bytes())
        prior = Path(pinned["assets"])
        if assets is not None and Path(assets).resolve()!=prior:
            raise ValueError("changing the model set requires a migration")
        assets = prior
    if assets is None:
        raise ValueError("first start needs --assets with the N01 checkpoint and local Qwen3.5-4B")
    world,language,revision = verify_assets(assets)
    specification = dict(assets=str(world.parent),visual=backbone.file_id(world),
                         backbone=revision,model=MODEL)
    if config.exists():
        if pinned!=specification:
            raise ValueError("different normal runtime configuration")
    else:
        from .intent import write_private
        write_private(config,specification)
    return world,language,revision


class Brain:
    """Headlong's sole cognitive owner. All external effects go through slot."""

    def __init__(self,controller,paths,*,restore_only=None):
        # The handover inspector uses the same durable projections. It has
        # a read-only DB, no boot record, command slot, channel or scheduler.
        self.inspection = restore_only is not None
        self.control = controller
        self.root = controller.state
        self.ledger = controller.ledger
        self.db = self.ledger.db
        self.epoch = self.ledger.epoch
        if self.inspection and (not controller.stop or not self.pause_file() or
                not self.db.execute("PRAGMA query_only").fetchone()[0]):
            raise ValueError("inspection requires a paused read-only snapshot")
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        world,language,self.revision = paths
        net,meta = world_fit.load(world)
        self.world_revision = meta["digest"]
        self.resident = None
        if (self.root/"resident.json").exists():
            from .resident_cursor import Cursor
            self.resident = Cursor(self.root,language,self.world_revision,self.revision,self.db)
        self.log = Journal(self.ledger,net,self.world_revision,self.revision,resident=self.resident,
                           readonly=self.inspection)
        if not self.inspection:
            inheritance.join(self.log)
        self.eye = sensory.Field(self.log,self.root)
        candidate = world.parent/"av-assets"/"recurrence.safetensors"
        self.temporal = candidate if candidate.exists() else None
        self.percepts = av_state.Percepts(self.log,self.temporal)
        self.experiences = av_recall.Experiences(self.log)
        self.theories = theory_graph.Notebook(self.log.history)
        self.practice = av_outcomes.Practice(self.log)
        self.visible = witnesses.Visible(self.log)
        if not self.inspection:
            self.visible.sync()
        self.device = controller.options.device
        self.profile = self.reasoning = self.rehearing = None
        if self.inspection or (self.root/"n04.json").exists() or (self.root/"n04.json").is_symlink():
            from . import release,native_memory
            if self.resident is None:
                raise ValueError("the active release requires the existing world state")
            self.profile = restore_only or release.active(self.root,language,self.log,
                                                  getattr(controller,"publication",None))
            self.reasoning = native_memory.Projection(self.profile.legacy,
                                                     implicit=self.profile.new_memory())
        if self.profile and not self.inspection:
            from .desktop_bridge import verify
            if (not getattr(controller.options,"desktop_input",False) or
                    verify(controller.options.bridge)!=self.profile.device):
                raise ValueError("the active release requires its pinned desktop and prefix ledger")
        if self.inspection:
            from types import SimpleNamespace
            self.channel = SimpleNamespace(endpoint=None)
            self.slot = SimpleNamespace(desktop_input=True,desktop_pointer=True,
                       tools=operations.allowed(True,True,True),scope=self.profile.device.get("scope"))
        else:
            binding = dict(release=self.profile.service) if self.profile else {}
            self.channel = worker.Channel(language,self.device,controller.options.accelerator,
                        middle_service=getattr(controller.options,"middle_service",None),**binding)
            self.slot = operations.Slot(self.root,controller.options.bridge,controller.options.desktop_pointer,
                                        getattr(controller.options,"desktop_input",False))
        self.budget = controller.options.effort
        self.wall = 0.
        self.input_mode = "attached" if controller.options.runtime_live else "preparation"
        if self.input_mode=="attached" and not self.slot.desktop_input:
            self.slot.tools.append("listen")
        self.live_since = time.monotonic()
        self.caught_up = self.input_mode!="attached"
        self.last_coverage = ("","")
        self.check_feed_after = 0.
        self.control_version = self.epoch*1000000
        self.external_pause = self.pause_file()
        self.active = self.order = self.last_error = self.latest = None
        self.intent = None
        self.service_detail = self.last_latency = self.problem = None
        self.last_plan_device = None
        self.calculators = {}
        self.accelerated = accelerator.enabled(self.channel.endpoint)
        self.next_check = 0.
        self.service_transition = None
        self.costs = Counter()
        self.computations = deque(maxlen=24)
        self.attempts = self.failures = 0
        self.running = False
        self.next_try = self.project_after = 0
        self.service = "cold"
        self.activities = a.Activities()
        self.effort = workspace.episodes.Effort()
        self.associations = workspace.Associations()
        self.visits = deque(maxlen=48)
        self.seen = set()
        self.requests = deque()
        self.pending_image = None
        self.pointer_uncertain = False
        self.decisions = Counter()
        self.revisions = Counter()
        self.returns = Counter()
        self.results = []
        self.writings = []
        self.imprints = {}
        self.projections = {}
        self.seen_images = {}
        self.alarms = {}
        self.image_cursor = None
        self.through = 0
        self.burst = 0
        self.interrupted = None
        self.last_commit = 0
        self.last_notice = 0
        self.recovery_count = 0
        self.cost_start = physiology.Cost.start()
        self.restore()
        if self.reasoning:
            self.reasoning.sync(self.log)
        if not self.inspection:
            self.boot()

    def pause_file(self):
        return (self.root/"PAUSE").exists()

    def paused(self):
        return self.pause_file() or self.control.stop

    def persist(self,tag,service,value,parents=(),**kwargs):
        ref = tag+":"+str(self.log.calls)
        self.log.record(ref,service,value,parents,**kwargs)
        return ref

    def restore(self):
        inflight = {}
        self.identity = None
        cursor = 0
        for item in self.log.history.events:
            if item.speaker==visuals.PIXELS:
                v = json.loads(item.content)
                visuals.verify_pixels(self.db,item.uid,v)
                self.projections[v["view"],v["desc"]["key"],tuple(v["desc"]["shape"])] = item.uid
            elif item.speaker==visuals.VERSION:
                v = json.loads(item.content)
                # The tensor's shape cannot stand for the pixel dimensions.
                # Older encodings remain readable for their original turn.
                if v.get("raster"):
                    self.imprints[v["view"],v["desc"]["key"],tuple(v["raster"])] = item.uid
                if v["desc"]["key"]=="requested-view":
                    pic = self.log.read(v["source"])["picture"]
                    self.seen_images[visuals.av_pointer_view.picture_key(pic)] = item.uid
            elif item.uid=="self:mission":
                self.identity = json.loads(item.content)
            elif item.speaker==a.VERSION:
                self.activities.put(json.loads(item.content))
            elif item.speaker in (a.ACTOR,a.INNER):
                row = json.loads(item.content)
                self.associations.accept(item.uid,row)
                if item.speaker==a.ACTOR:
                    self.decisions[row["request"]["tool"]] += 1
                else:
                    self.revisions[row["kind"]] += 1
                cursor = max(cursor,row["cursor"])
            elif item.speaker==a.REPORT:
                row = json.loads(item.content)
                inflight.pop(row["effect"],None)
                self.account(item.uid,row)
            elif item.speaker==av_outcomes.VERSION:
                self.practice.remember(item.uid,json.loads(item.content))
            elif item.speaker==a.MEMORY:
                self.writings.append(item.uid)
            elif item.speaker==a.LANGUAGE:
                row = json.loads(item.content)
                if row["kind"]=="inference":
                    self.costs[row["op"]] += 1
                    self.computations.append(row)
                    if row["op"]=="plan" and row["result"].get("output_device"):
                        self.last_plan_device = row["result"]["output_device"]
                elif row["kind"]=="working":
                    self.associations.presented(row["turn"],row["codes"])
                    self.visits.extend(row.get("glances",[]))
                elif row["kind"]=="intention":
                    self.intent = item.uid
                elif row["kind"]=="started":
                    self.interrupted = item.uid
                    if row.get("considers")==self.intent:
                        self.intent = None
                elif row["kind"]=="end":
                    self.interrupted = None
                    self.associations.bound.pop(row["turn"],None)
            elif item.speaker==a.CONTROL:
                row = json.loads(item.content)
                if row["kind"] in ("prepared","issued"):
                    inflight[row["id"]] = row
                if row["kind"]=="deadline":
                    self.seen.add(row["bound"])
        if len(inflight)>1:
            raise ValueError("multiple outstanding execution leases")
        if inflight:
            self.order = next(iter(inflight.values()))
        self.through = cursor
        # Only operator deliveries newer than a committed snapshot are pending.
        for e in self.log.history.events[cursor:]:
            if e.speaker==witnesses.VERSION and self.log.history.available(e.uid,stamp()):
                self.notify("input",e.uid)
        if getattr(self,"inspection",False) and (self.interrupted or self.order):
            raise ValueError("incomplete handover, preserve original evidence")
        if self.interrupted:
            with self.db:
                transaction(self.db)
                self.persist("end",a.LANGUAGE,dict(kind="end",turn=self.interrupted,status="interrupted",
                                  reason="earlier_process_ended"))
            self.notify("service")
        if self.order:
            self.recover_effect()

    def recover_effect(self):
        """A missing acknowledgement never grants another execution attempt."""
        order = self.order
        result = dict(reason="stopped_before_dispatch")
        status = "cancelled"
        if order["kind"]=="issued":
            status = "unknown"
            result = dict(reason="incomplete_receipt")
            if order["tool"] in operations.WRITES:
                try:
                    known = operations.confirm_note(self.root,order)
                except (OSError,ValueError):
                    known = None
                if known:
                    status,result = "confirmed",known
        prefix = operations.recover_prefix(self.root,order)
        if prefix:
            result["sequence"] = prefix
        self.recovery_count += 1
        self.receive(dict(effect=order["id"],tool=order["tool"],status=status,result=result,
                          actual_start=None,actual_end=None,picture=None,source="reconciliation",
                          reconciled_at=stamp(),cost=None))

    def boot(self):
        with self.db:
            transaction(self.db)
            if self.identity is None:
                self.identity = dict(mission=a.MISSION,source="user-and-operator",
                        environment="获准的个人计算环境。图片和报告可能来自不同时间。工具范围以当前配置为准。",
                        established=stamp())
                self.log.record("self:mission",a.CONTROL,dict(self.identity,kind="mission"),kind="report")
            summary = dict(kind="boot",entry=ENTRY,epoch=self.epoch,revision=self.revision,
                     visual=self.world_revision,control=self.control_version,mode=self.input_mode,
                     requested_device=self.device,world_device=str(next(self.log.net.parameters()).device),
                     external_math=bool(self.channel.endpoint),endpoint_attached=self.accelerated,
                     previous_plan_device=self.last_plan_device,
                     tools=self.slot.tools,bridge=self.slot.scope,budget=self.budget,
                     paused=self.external_pause,authority="headlong-single-writer",prior=self.log.tail,
                     code=backbone.file_id(__file__),worker=backbone.file_id(worker.__file__))
            if self.resident:
                summary["resident"] = self.resident.status()
            if getattr(self,"profile",None):
                summary.update(middle=self.profile.version,
                               reasoning_cost=dict(self.reasoning.total))
            self.persist("boot",a.CONTROL,summary,kind="receipt",exhibit=dict(boot=ENTRY))
        state = self.activities.get()
        if state is None or state["phase"] not in a.REST:
            self.notify("service")
        elif state.get("watch") and state["watch"]["bound"] in self.seen:
            self.notify("deadline")

    def account(self,uid,row):
        self.results.append(uid)
        self.latest = uid
        self.returns[row["status"]] += 1
        if row.get("picture"):
            self.pending_image = uid
        if row["tool"] in ("mouse","keys") and row["status"]=="unknown":
            self.pointer_uncertain = True
        if row["tool"]=="look" and row["status"]=="confirmed" and row.get("picture"):
            self.pointer_uncertain = False

    def status(self):
        view = self.log.status()
        state = self.activities.get()
        return dict(model=MODEL,entry=ENTRY,revision=self.revision,visual=self.world_revision,
                    middle=self.profile.version if getattr(self,"profile",None) else None,
                    resident=self.resident.status() if self.resident else None,
                    history=view["session"]["version"],world_state=view["session"]["state"],
                    trajectory=view["tail"],calls=view["calls"],inherited=self.log.base,
                    scene_updates=self.log.session.owner.observations,mode=self.input_mode,
                    sensing=self.eye.counters,perception=self.percepts.status(),
                    coverage=av_coverage.current(self.eye,self.percepts,stamp())
                             if self.input_mode=="attached" else None,
                    encounters=len(self.experiences.episodes),imprints=len(self.imprints),inferences=dict(self.costs),
                    actions=dict(self.decisions),receipts=dict(self.returns),latest=self.latest,
                    workspace_updates=dict(self.revisions),
                    evidence=self.visible.status(),writings=len(self.writings),control=self.control_version,
                    activity=None if not state else {k:state.get(k) for k in ("id","phase","revision","watch")},
                    pending=None if not self.active else dict(id=self.active.uid,operation=self.active.stage,
                              age=round(time.monotonic()-self.channel.start,3),cancelled=self.active.cancelled),
                    effect=None if not self.order else {k:self.order.get(k) for k in ("id","kind","tool")},
                    model_seconds=round(self.wall,4),budget_seconds=self.budget,paused=self.paused(),
                    state=self.lifecycle(),service=self.service,service_info=self.service_detail,
                    last_plan_device=self.last_plan_device,accelerator_attached=self.accelerated,
                    requested_device=self.device,world_device=str(next(self.log.net.parameters()).device),
                    tools=self.slot.tools,error=self.last_error,
                    queue=len(self.alarms)+len(self.requests),last_inference=self.last_latency,
                    retries=self.attempts,recovered=self.recovery_count,owner_epoch=self.epoch)

    def lifecycle(self):
        if self.paused():
            return "paused"
        if self.active:
            return "cancelling" if self.active.cancelled else "deliberating"
        if self.order:
            return "waiting_tool"
        if self.service in ("unavailable","budget","reserve","missing","format_error","projection_error"):
            return self.service
        state = self.activities.get()
        if self.requests or self.alarms:
            return "scheduled"
        if state and state["phase"] in ("wait","rest","pause_activity"):
            return state["phase"]
        return "awake_idle"

    def permit(self):
        if self.paused():
            return "paused"
        if self.wall>=self.budget:
            return "budget"
        return physiology.admission(physiology.resources(self.root),regulation.LIMITS)

    def notify(self,reason,ref=None,when=None):
        when = when or stamp()
        if reason=="input":
            self.requests.append((reason,ref,when))
            return
        if reason in a.EVENTS and not self.activities.relevant(reason):
            return
        if reason=="visual" and reason in self.alarms:
            old = self.alarms[reason]
            self.alarms[reason] = (ref,old[1],old[2]+1)
        else:
            self.alarms[reason] = (ref,when,1)

    def wake(self,trigger):
        if getattr(self,"inspection",False):
            raise RuntimeError("an inspection cannot become a running owner")
        if trigger not in ("timer","startup","inbox"):
            raise ValueError("unknown neural trigger")
        self.running = True
        self.control.arm(int(time.time()))
        return dict(status="registered")

    def excluded_alarms(self,state):
        """Recheck events queued while an earlier plan was computing.

        Keep events and observations in history. This filters pending wakes
        only when the model has actually entered a more selective wait.
        """
        return {key:dict(ref=ref,first=t,count=count)
                for key,(ref,t,count) in self.alarms.items()
                if key in a.EVENTS and not self.activities.relevant(key,state)}

    def changed(self,event):
        self.visible.sync()
        if event["kind"] in witnesses.KINDS:
            ref = witnesses.uid(event["id"])
            self.notify("input",ref)
            # Operator notes may be relevant even during an event wait.
            self.attempts = 0
            self.next_try = 0.
            if self.active:
                h = self.log.history
                if any(not h.available(k,stamp()) for k in self.active.snapshot["refs"].values()):
                    self.interrupt("basis_revised")

    def control_state(self,pause):
        marker = self.root/"PAUSE"
        if marker.is_symlink():
            raise PermissionError("invalid pause marker")
        if pause:
            with marker.open("a"):
                pass
        else:
            marker.unlink(missing_ok=True)
        self.observe_pause()
        return dict(paused=self.paused(),version=self.control_version)

    def observe_pause(self):
        current = self.pause_file()
        if current==self.external_pause:
            return
        self.external_pause = current
        self.control_version += 1
        with self.db:
            transaction(self.db)
            self.persist("lifecycle",a.CONTROL,dict(kind="pause" if current else "resume",
                         control=self.control_version,time=stamp()),kind="receipt")
        if current:
            self.slot.cancel()
            self.interrupt("user_pause")
        else:
            self.notify("control")
            self.attempts = 0
            self.next_try = 0.

    def ingest(self,stream,packet,recorded,*,relay_at=None):
        if self.paused():
            return dict(status="paused")
        if not recorded and self.input_mode!="attached":
            raise ValueError("current sensors were not enabled for this launch")
        if recorded and self.input_mode=="attached":
            raise ValueError("send historical evidence during preparation, not as the current device")
        if isinstance(packet,dict) and packet.get("av")==1:
            if recorded or self.input_mode!="attached" or relay_at is None:
                raise ValueError("perception requires the attached private stream")
            try:
                r = self.percepts.accept(stream,packet,relay_at)
            except Exception:
                self.db.rollback()
                self.log.restore()
                self.percepts = av_state.Percepts(self.log,self.temporal)
                raise
            if r.get("attention"):
                self.notify("sound",r["uid"])
            if r.get("retired") and self.active:
                if r["retired"] in self.active.snapshot["refs"].values():
                    self.interrupt("superseded_transcript")
            if self.slot.listening:
                req = self.slot.listening
                req.match(stream,packet["data"],r["uid"])
                if not req.report and req.intent["capture_source"]==stream:
                    r["listen"] = req.intent
            elif getattr(self,"rehearing",None):
                req = self.rehearing
                req.match(stream,packet["data"],r["uid"])
                self.review_hearing()
                if self.rehearing and req.intent["capture_source"]==stream:
                    r["listen"] = req.intent
            return r
        with self.db:
            transaction(self.db)
            try:
                r = self.eye.consume(stream,packet,recorded,relay_at=relay_at)
                if (self.resident and r.get("ready") and not r.get("duplicate")
                        and self.resident.current=="scene:"+r.get("uid","")):
                    look = self.resident
                    self.persist("outlook","resident-outlook/1",
                                 dict(kind="passive",view=look.current,
                                      forecast=look.background,paired=look.settled,after=look.after),
                                 [look.current])
                if r.get("signal") and self.running:
                    self.ledger.audit("neural_wake",source=r["ref"],recorded=recorded)
            except Exception:
                self.db.rollback()
                self.log.restore()
                self.eye = sensory.Field(self.log,self.root)
                raise
        if not recorded and not r.get("duplicate"):
            self.caught_up = av_coverage.current(self.eye,self.percepts,stamp())["live"]
        if r.get("signal"):
            body = self.log.read(r["uid"])["summary"]
            if body["active"]:
                self.notify("sound",r["uid"])
            if (body["errors"] or body["view_missing"] or packet["terminal"] or
                    (packet["seq"]==0 and self.eye.freshness.boundary)):
                self.notify("coverage",r["uid"])
            if (body["fine"]["counts"]["novel"] or packet["seq"]==0
                    or body["fine"]["reasons"].get("nonreturn")):
                self.notify("visual",r["uid"])
        return dict(status="accepted",**r)

    def clock(self):
        now = stamp()
        tick = time.monotonic()
        if self.input_mode=="attached" and tick>=self.check_feed_after:
            self.check_feed_after = tick+.5
            status = av_coverage.current(self.eye,self.percepts,now)
            self.caught_up = status["live"]
            issue = av_coverage.issues(status)
            if (issue!=self.last_coverage and not self.paused()
                    and tick-self.live_since>=2*av_coverage.AUDIO_REPORT):
                with self.db:
                    transaction(self.db)
                    ref = self.persist("link",a.CONTROL,dict(kind="coverage",state=status,
                             previous=self.last_coverage,at=now),kind="receipt")
                self.last_coverage = issue
                self.notify("coverage",ref,now)
                self.control.project()
        for key,due,ref in self.activities.times():
            if now>=due and ref not in self.seen:
                with self.db:
                    transaction(self.db)
                    self.persist("due",a.CONTROL,dict(kind="deadline",activity=key,bound=ref,
                                 due=due,actual=now),kind="receipt")
                self.seen.add(ref)
                self.notify("deadline",ref)
                self.control.project()

    def service_change(self):
        """A lease coming or going is a real event, not evidence of a model call."""
        if self.channel.endpoint is None or time.monotonic()<self.next_check:
            return
        self.next_check = time.monotonic()+1.
        attached = accelerator.enabled(self.channel.endpoint)
        if attached==self.accelerated:
            return
        when = stamp()
        with self.db:
            transaction(self.db)
            change = dict(kind="provider",at=when,attached=attached,local=self.device,
                          last_plan_device=self.last_plan_device)
            key = self.persist("provider",a.CONTROL,change,kind="receipt")
        self.accelerated = attached
        self.service_transition = change
        # Capacity can route the next job, but is not a cognitive demand.
        self.control.project()

    def triggers(self):
        urgent = []
        while self.requests and len(urgent)<4:
            urgent.append(self.requests.popleft())
        kinds = [k for k,_,_ in urgent]
        times = [t for _,_,t in urgent]
        refs = [k for _,k,_ in urgent if k]
        merged = 0
        for reason,(ref,t,amount) in self.alarms.items():
            kinds.append(reason)
            times.append(t)
            if ref:
                refs.append(ref)
            merged += amount-1
        self.alarms.clear()
        if not kinds:
            raise RuntimeError("deliberation requires an event or activity")
        return dict(kinds=kinds,earliest=min(times),refs=list(dict.fromkeys(refs)),merged=merged)

    def begin(self):
        triggers = self.triggers()
        snap = workspace.snapshot(self,triggers)
        self.active = work = Work("turn:"+str(self.log.calls),snap)
        if self.resident:
            if getattr(self,"profile",None):
                snap["middle"] = self.profile.version
                if self.reasoning.implicit:
                    snap["implicit"] = self.reasoning.implicit.version
                snap["unfinished"] = self.activities.unfinished(snap["activity"])
                self.resident.perspective(work,middle=True)
            else:
                self.resident.perspective(work)
        theory_graph.present(self.log,self.theories,self.resident,snap)
        if self.intent and self.order is None:
            self.review_intent(snap,self.intent)
            self.intent = None
        frames = []
        if snap["images"]:
            uid = snap["images"][0]
            result = self.log.read(uid)
            image = visuals.retrieve(self.db,result["picture"])
            scene,point = visuals.requested(self.db,result,image,uid)
            frames.append(scene)
            local = visuals.recheck(self.log,snap.get("investigating"),image,result,uid)
            if local:
                frames.append(local)
                wider = visuals.neighborhood(uid,image,result["result"],local["context"])
                if wider:
                    frames.append(wider)
            if point and len(frames)<3:
                frames.append(point)
            if snap.get("perception"):
                thread = snap.get("investigating") or {}
                delta = av_consequence.sample(self.log,uid,result,image,self.results,
                    thread.get("早先范围"),snap["when"],
                    lambda k:workspace.select_for_model(None,snap,None,k,{})["ref"])
                if delta:
                    snap["data"]["两次实拍的差异"] = delta
        if self.eye.last_condition and (not frames or len(frames)==1 and "visual" in triggers["kinds"]):
            frames += visuals.field(self.log,self.eye,[self.log.read(x) for x in snap["cues"]])
        if not snap["images"]:
            extra = visuals.periphery(self.eye,snap["when"],self.visits,self.percepts.v,
                                      self.experiences.focus.resume(snap["when"]))
            if extra:
                if snap.get("perception") and self.eye.canvas:
                    # Use the larger context from the same capture as the crop.
                    # The old 160x100 field remains available to the predictor.
                    wide = visuals.panorama(self.eye)
                    if wide and frames and frames[0]["key"]=="overview":
                        frames[0] = wide
                        snap["panorama"] = dict(ref=wide["source"],**wide["context"])
                frames.insert(1,extra)
                snap["detail"] = dict(ref=extra["source"],**extra["area"])
        # Header and actual question have separate hashes. This permits an
        # audit of a cancelled encode without inventing a generated plan.
        if not snap["images"]:
            match = self.experiences.surfaces.match(self.eye,snap)
            if match:
                snap["overlap_bid"] = match
        work.frames = self.experiences.focus.allocate(snap,frames[:3])
        if snap.get("overlap"):
            work.frames = self.experiences.surfaces.pair(self.eye,snap["overlap"])
        if snap.get("motor")==pointer.MOTOR:
            work.frames = visuals.av_pointer_view.visible(work.frames,snap)
        pointer.register(snap,work.frames)
        if self.slot.desktop_pointer and self.eye.last_condition and not self.eye.recorded:
            ref = self.eye.last_condition["uid"]
            snap["pointing"] = dict(ref=ref,shape=self.eye.last["shape"],
                    visible=any(f["key"]=="overview" and f["source"]==ref for f in work.frames))
        with self.db:
            transaction(self.db)
            self.log.record(work.uid,a.LANGUAGE,dict(kind="started",history=snap["history"],
                  at=snap["when"],control=snap["control"],trigger=triggers,model=self.revision,
                  visual=self.world_revision,version=snap["version"],owner=self.epoch,
                  activity=snap["activity"],observed_state=snap["state"],
                  considers=snap.get("considers"),**({"middle":snap["middle"]} if snap.get("middle") else {})),
                  kind="receipt",
                  exhibit=dict(opened=True,queue_s=round((snap["when"]-triggers["earliest"])/1e6,4)))
        if self.resident and self.resident.meaning:
            work.outlook = self.resident.meaning.freeze(self.resident,work,self.log)
            if work.outlook:
                work.samples = list(work.outlook.todo)
                return self.next_measurement(work)
        self.continue_request(work)

    def next_measurement(self,work):
        # Share the ordinary cognition slot, cancellation and device accounting.
        # The posterior and intended action remain fixed across prefill.
        from . import experience_meaning
        reader = self.resident.meaning
        if not reader or not reader.current(self.resident,work.outlook):
            return self.end(work,"cancelled","revised_semantic_basis")
        if work.samples:
            frame = work.prefill = experience_meaning.from_log(self.log,work.samples[0])
            req = experience_meaning.request(self.revision,frame)
            return self.send(work,"meaning",**{k:v for k,v in req.items() if k not in ("op","revision")})
        work.prefill = None
        with self.db:
            transaction(self.db)
            record,pred = reader.estimate(self,work,stamp())
        reader.condition(self.resident,work,record,pred)
        self.theories.consequences(self.log,work.snapshot)
        return self.continue_request(work)

    def continue_request(self,work):
        direct = (not getattr(self,"profile",None) and self.accelerated and work.snapshot.get("perception")
                  and not accelerator.SENSITIVE.search(canonical(work.snapshot))
                  and accelerator.enabled(self.channel.endpoint))
        while len(work.codes)<len(work.frames):
            frame = work.frames[len(work.codes)]
            idx = frame["view"],frame["key"],tuple(frame["shape"])
            old = self.imprints.get(idx)
            if old is not None:
                work.codes.append(old)
                continue
            if direct:
                if idx not in self.projections:
                    with self.db:
                        transaction(self.db)
                        self.projections[idx] = visuals.bind_pixels(self.log,frame)
                work.codes.append(self.projections[idx])
                continue
            self.send(work,"encode",**{k:frame[k] for k in ("shape","key","source","rgb")})
            return
        # At most one local encoder batch in the existing single math slot.
        # The source frontier stays fixed while new sensor packets may arrive.
        if work.snapshot.get("implicit") and work.passages is None:
            current = self.reasoning.sync(self.log,work.snapshot["history"]).implicit
            work.passages = current.missing(self.log.history,work.snapshot)
            if work.passages:
                return self.send(work,"associate",version=current.version,passages=work.passages)
        for code,source in zip(work.codes,work.frames):
            details = dict(来源=source["key"],编码尺寸=source["shape"],使用旧编码=(
                       not direct and self.log.history.positions[code]<work.snapshot["history"]))
            if source.get("point"):
                p = source["point"]
                details.update(原图范围=p["rect"],采集时刻=p["when"],
                               距本次快照秒=round(work.snapshot["when"]/1e6-p["when"],2))
            if source.get("area"):
                p = source["area"]
                details.update(来源="原分辨率局部",原图范围=p["rect"],
                               距本次快照秒=round(work.snapshot["when"]/1e6-p["when"],2))
            if source.get("context"):
                p = source["context"]
                label = "操作回执当前局部" if source["key"].startswith("check/") else "全景缩图"
                if source["key"].startswith("hotspot/"):
                    label = "同次实拍的指针周围，环境底图与实测指针层"
                if source["key"].startswith("surround/"):
                    label = "同一实拍里包含图二的较大区域"
                    if p.get("contacts"):
                        details["延伸到可见区域边缘的笔画或形状"] = p["contacts"]
                        details["覆盖范围"] = "边缘以外尚未看见，不能据此确认完整性"
                details.update(来源=label,原图范围=p["rect"],
                               距本次快照秒=round(work.snapshot["when"]/1e6-p["when"],2))
            mark = source.get("cursor_mark")
            if mark:
                details.update(黄圈热点原屏像素=mark["point"],黄圈中心图内像素=mark["center"],
                               指针测量距快照秒=round(work.snapshot["when"]/1e6-mark["when"],3))
                if mark["map"]:
                    details.update(来源="全屏指针位置示意，不是实拍内容")
            layer = source.get("cursor_layer")
            if layer:
                details.update(实拍指针热点=layer["point"],
                               指针采样距快照秒=round(work.snapshot["when"]/1e6-layer["sampled"],2))
            elif not mark and work.snapshot.get("perception"):
                details.update(指针图层="未叠加")
            work.labels.append(workspace.select_for_model(self.log,work.snapshot,code,source["source"],details))
        if not work.codes or not work.codes[0].startswith("reduced:"):
            workspace.compare_last_view(self,work)
        if not work.snapshot.get("perception"):
            self.associations.recall(self.log,work)
        else:
            av_focus.register(work.snapshot,work.frames)
            self.experiences.readings.offer(work.snapshot,work.frames,work.labels)
            self.practice.offer(work.snapshot,work.frames)
        work.text = workspace.prompt(work.snapshot,work.labels)
        options = dict(seed=decoding.seed())
        if getattr(self,"profile",None):
            try:
                options["middle"] = workspace.resume(self.log,self.reasoning,work,
                                      self.profile.version,self.profile.tokenizer)
            except ValueError as exc:
                return self.unavailable(work,"working_set_"+str(exc)[:96])
        if work.snapshot.get("desktop_input"):
            from . import proposal_format
            options["answer_schema"] = proposal_format.build(work.snapshot)
            work.snapshot["answer_format"] = proposal_format.binding(options["answer_schema"])
        budget = getattr(self.control.options,"thinking_tokens",0)
        if work.middle:
            options["thinking"] = budget or self.profile.thinking
        elif (budget and self.accelerated and accelerator.enabled(self.channel.endpoint)
                and not accelerator.SENSITIVE.search(work.text)):
            options["thinking"] = budget
        # Execution provenance, never an additional textual cue to the model.
        work.snapshot["sampling"] = decoding.profile(options["seed"],bool(options.get("thinking")))
        glances = [f["key"] for f in work.frames if f.get("area")]
        if (work.snapshot.get("directed") or {}).get("本次同范围实拍"):
            glances = ["examined/"+k if k.startswith("region/") else k for k in glances]
        with self.db:
            transaction(self.db)
            if work.neural:
                work.snapshot["numeric"] = attachment(self.db,canonical(work.neural).encode())
            if work.middle:
                work.snapshot["material"] = attachment(self.db,canonical(work.middle).encode())
            link = attachment(self.db,canonical(dict(context=work.snapshot,prompt=work.text)).encode())
            work.binding = link
            self.persist("working",a.LANGUAGE,dict(kind="working",turn=work.uid,request=link,
                         codes=work.codes,at=stamp(),prompt=digest(work.text),state=work.snapshot["state"],
                         perception=bool(work.snapshot.get("perception")),glances=glances),
                         [work.uid,*work.codes],exhibit=dict(images=len(work.codes)))
        self.experiences.bind(work.uid,work.snapshot,link,work.codes)
        self.visits.extend(glances)
        self.associations.presented(work.uid,work.codes)
        limit = self.control.options.tokens
        self.send(work,"plan",read=[visuals.code(self.log,u) for u in work.codes],
                  prompt=work.text,limit=limit,neural=work.neural,**options)

    def send(self,work,stage,**data):
        work.stage = stage
        permit = self.permit()
        if permit!="admit":
            self.service = permit
            self.end(work,"held",permit)
            return
        work.asked = stamp()
        try:
            views = [work.prefill] if stage=="meaning" else work.frames
            self.channel.send(dict(op=stage,revision=self.revision,**data),views)
        except (OSError,ValueError) as e:
            self.unavailable(work,type(e).__name__)

    def interrupt(self,reason):
        if self.active and not self.active.cancelled:
            self.active.cancelled = reason
            self.active.cancel_at = time.monotonic()
            self.channel.interrupt()

    def end(self,work,outcome,reason=None):
        self.associations.bound.pop(work.uid,None)
        with self.db:
            transaction(self.db)
            self.persist("end",a.LANGUAGE,dict(kind="end",turn=work.uid,status=outcome,reason=reason,
                         time=stamp()),[work.uid],exhibit=dict(closed=outcome))
        self.active = None

    def unavailable(self,work,reason):
        self.failures += 1
        self.last_error = reason
        self.service = "unavailable"
        self.next_try = time.monotonic()+min(600.,30.*2**min(5,self.failures-1))
        self.notify("service")
        self.end(work,"unavailable",reason)

    def repair(self,work,reason):
        self.problem = a.clean(reason,280)
        self.attempts += 1
        self.end(work,"rejected",self.problem)
        if self.attempts<=2:
            self.notify("receipt")
        else:
            self.last_error = self.problem
            self.service = "format_error"
            # A malformed proposal has no effect to retry. A fresh turn
            # after a short cooldown must still be able to use new evidence.
            self.next_try = time.monotonic()+5.

    def result(self,work,reply):
        wall = reply["wall"]
        self.wall += wall
        self.costs[work.stage] += 1
        self.last_latency = round(wall,3)
        value = reply.pop("value",None)
        retained = reply.pop("native_partial",None)
        if value and work.middle:
            retained = value.pop("native",None)
        stats = {}
        if value:
            for key in ("input_device","output_device","tokens","prepare_s","first_s",
                        "generation_s","truncated","context","imprints","pixels","encode_s","deliberation","sampling","answer_start","answer_format"):
                if key in value:
                    stats[key] = value[key]
            if work.stage=="plan":
                try:
                    if work.snapshot.get("implicit") and a.is_prose(value["answer"]):
                        stats["schema"] = "prose"
                        draft = None
                    else:
                        draft = a.decode(value["answer"])
                    if isinstance(draft,dict):
                        stats["schema"] = {k:type(v).__name__ for k,v in draft.items()
                                           if k in a.FIELDS or k=="input"}
                except (ValueError,RecursionError):
                    stats["schema"] = "unparsed"
        if reply.get("service"):
            info = reply["service"]
            self.calculators[info["embedding"]] = info
            if self.service_detail is None:
                self.service_detail = info
        if work.stage=="plan" and stats.get("output_device"):
            self.last_plan_device = stats["output_device"]
            self.service_detail = self.calculators.get(self.last_plan_device)
        with self.db:
            transaction(self.db)
            # Retain the unmodified draft even on rejected or truncated output.
            draft = None
            if work.stage=="plan" and value and isinstance(value.get("answer"),str):
                draft = attachment(self.db,value["answer"].encode())
            if work.neural and work.stage=="plan" and value and value.get("neural"):
                if work.middle:
                    from .middle_service import returned
                else:
                    from .daily_adapter import returned
                response = value["neural"]
                try:
                    returned(response,work.neural,value)
                    work.semantic = attachment(self.db,canonical(response).encode())
                    stats["neural"] = {k:v for k,v in response.items() if k!="write"}
                except (ValueError,KeyError,TypeError,RuntimeError):
                    stats["neural"] = None
            timing = dict(kind="inference",turn=work.uid,op=work.stage,draft=draft,
                         semantic_ref=work.semantic,
                         asked=work.asked,report=reply,service=reply.get("service"),result=stats,
                         delivered=stamp(),cancelled=work.cancelled,
                         response=digest(value) if value else None)
            if work.stage=="associate" and value and not work.cancelled and not self.paused():
                try:
                    self.reasoning.implicit.validated(value,work.passages)
                except (KeyError,ValueError,TypeError,RuntimeError,OverflowError):
                    value = None
                else:
                    timing["association"] = attachment(self.db,canonical(value).encode())
            if work.stage=="plan" and work.middle:
                from . import native_memory
                reason = work.cancelled or ("paused" if self.paused() else None) or reply.get("error")
                try:
                    if value and not retained:
                        raise ValueError("missing reasoning receipt")
                    timing["reasoning"] = native_memory.seal(self.log,work,retained,reason,
                                                            timing["delivered"])
                except (KeyError,ValueError,TypeError):
                    work.semantic = timing["semantic_ref"] = None
                    timing["reasoning"] = native_memory.seal(self.log,work,None,"unverified",
                                                            timing["delivered"])
            self.persist("math",a.LANGUAGE,timing,[work.uid],
                         exhibit=dict(operation=work.stage,wall=round(wall,4)))
        if timing.get("association"):
            self.reasoning.implicit.accept(value,work.passages)
        self.computations.append(timing)
        if work.cancelled or self.paused():
            return self.end(work,"cancelled",work.cancelled or "paused")
        if not value:
            return self.unavailable(work,reply.get("cause",reply.get("error","no_output")))
        self.last_error = None
        self.failures = 0
        self.service = "ready"
        if work.stage=="associate":
            return self.continue_request(work)
        if work.stage=="meaning":
            reader = self.resident.meaning
            if not reader or not reader.current(self.resident,work.outlook):
                return self.end(work,"cancelled","revised_semantic_basis")
            try:
                with self.db:
                    transaction(self.db)
                    reader.sample(self,work,work.samples[0],work.prefill,value)
            except (KeyError,ValueError,TypeError,RuntimeError) as exc:
                return self.unavailable(work,"invalid_measurement_"+type(exc).__name__)
            work.samples.pop(0)
            return self.next_measurement(work)
        if work.stage=="encode":
            source = work.frames[len(work.codes)]
            with self.db:
                transaction(self.db)
                code = visuals.remember(self.log,value,source)
            self.imprints[source["view"],source["key"],tuple(source["shape"])] = code
            work.codes.append(code)
            return self.continue_request(work)
        # GPU projection is recomputed from the same pixels. Its numerical
        # state is independently fingerprinted; never relabel it as a CPU hit.
        if reply.get("route")==accelerator.PROTOCOL:
            bound = value.get("pixels")==[x["view"] for x in work.frames]
        else:
            bound = value["imprints"]==[self.log.read(k)["desc"]["seal"] for k in work.codes]
        if work.neural and not work.semantic:
            return self.unavailable(work,"unverified_neural_response")
        if (self.resident and (work.snapshot["resident"]["version"]!=self.resident.release.version
                or work.snapshot["resident"]["generation"]!=self.resident.generation
                or work.middle and (work.neural["version"]!=self.profile.version or
                   any(not self.log.history.available(k,stamp()) for k in work.middle["dependencies"])))):
            self.notify("revision")
            return self.end(work,"cancelled","outdated_neural_basis")
        if value.get("answer_format")!=work.snapshot.get("answer_format"):
            return self.unavailable(work,"unexpected_answer_format")
        if value.get("sampling")!=work.snapshot.get("sampling"):
            return self.unavailable(work,"unexpected_sampling_profile")
        if value["context"]!=digest(work.text) or not bound:
            return self.unavailable(work,"inference_working_set_changed")
        try:
            if work.middle and not self.theories.sync(self.log.history).knowledge.valid(
                    self.log.history,work.snapshot.get("beliefs",{}),stamp()):
                self.notify("revision")
                return self.end(work,"cancelled","evidence_revised")
            proposal = a.parse(value["answer"],value["truncated"],snapshot=work.snapshot)
            args,refs = a.dispatchable(proposal,work.snapshot)
            work.attention = av_interests.bind(proposal,work.snapshot)
            reappraisal.check(self.log.history,proposal,work.snapshot,refs,stamp())
            if proposal.get("tool"):
                operations.validate(proposal["tool"],args)
            self.activities.select(proposal)
            pointing = None
            if proposal.get("tool") in ("mouse","keys"):
                from . import desktop_input
                if self.pointer_uncertain:
                    raise ValueError("上次输入结果未知，需先拍照核实")
                anchors = [pointer.anchor(self.log,work.snapshot,step)
                           for step in desktop_input.targets(proposal["tool"],args)]
                pointing = anchors[0] if proposal["tool"]=="mouse" else anchors
                if work.snapshot.get("confirmation") and a.decode(value["answer"]).get("input")=="<confirm>":
                    desktop_input.check_anchors(work.snapshot["confirmation"]["anchors"],anchors)
        except (ValueError,OverflowError,TypeError) as e:
            return self.repair(work,str(e))
        if not proposal.get("tool"):
            return self.revise(work,proposal,refs)
        return self.consider_input(work,proposal,args,refs,pointing)

    def consider_input(self,work,proposal,args,refs,pointing):
        """Freeze a forecast for the resolved proposal before granting a lease."""
        # Never let an answer formed before settlement inherit the lease.
        bound_prediction = work.snapshot.get("prospect")
        if (work.middle and self.resident and self.order is None and not self.paused()
                and not work.snapshot["data"].get("在途操作")
                and work.snapshot["control"]==self.control_version
                and (not bound_prediction or
                    bound_prediction["parameters"]!=digest([proposal["tool"],args]))):
            # One author and one lease. Prediction uses this actual proposal,
            # before any tool dispatch. No forced second reasoning pass.
            try:
                future = self.log.session.owner.prospect(self.resident,
                            tool=proposal["tool"],args=args,refs=refs,permitted=True)
            except ValueError:
                future = None
            bound_prediction = dict(intent=work.uid,issued=False,forecast=future,
                basis="same-proposal",dependencies=refs,
                parameters=digest([proposal["tool"],args]),made=stamp())
            if not future:
                bound_prediction["unavailable"] = "missing_physical_prefix"
            if self.resident.meaning and work.outlook:
                with self.db:
                    transaction(self.db)
                    self.resident.meaning.before_input(self,work,proposal,args,refs,
                                                        bound_prediction,stamp())
            work.snapshot["prospect"] = bound_prediction
        if (self.order is not None or work.snapshot["data"].get("在途操作") or
                self.resident and (not bound_prediction or
                bound_prediction["parameters"]!=digest([proposal["tool"],args]))):
            return self.defer(work,proposal,args,refs,pointing)
        self.prepare(work,proposal,args,refs,pointing)

    def defer(self,work,proposal,args,refs,pointing=None):
        """Remember an unissued intention, without an effect ID or reservation."""
        if self.paused() or work.snapshot["control"]!=self.control_version:
            return self.end(work,"cancelled","control_changed")
        at = stamp()
        with self.db:
            transaction(self.db)
            body = dict(kind="intention",turn=work.uid,at=at,control=self.control_version,
                        activity=work.snapshot["activity"],scope=work.snapshot["scope"],
                        generation=self.resident.generation if self.resident else None,
                        refs=refs,proposal=attachment(self.db,canonical(
                             dict(request=proposal,args=args)).encode()))
            if work.snapshot.get("desktop_input"):
                body["anchors"] = [pointing] if proposal["tool"]=="mouse" else pointing or []
            self.intent = self.persist("intention",a.LANGUAGE,body,[work.uid])
        self.end(work,"unissued")
        if self.order is None:
            self.notify("intention",self.intent)

    def review_intent(self,snap,ref):
        from .trajectory import materialize
        row = self.log.read(ref)
        snap["considers"] = ref
        now = snap["when"]
        if (row["scope"]!=snap["scope"] or row["control"]!=snap["control"]
                or self.resident and row.get("generation")!=self.resident.generation
                or any(not self.log.history.available(k,now) for k in row["refs"])):
            snap["data"]["原意向"] = "未派发，条件已失效"
            return
        intent = json.loads(materialize(self.db,row["proposal"]))
        request = intent["request"]
        if self.resident:
            try:
                forecast = self.log.session.owner.prospect(self.resident,
                         tool=request["tool"],args=intent["args"],refs=row["refs"],
                         permitted=request["tool"] in snap["tools"])
            except ValueError:
                # Unavailable forecasts are explicit and confer no authority.
                forecast = None
            snap["prospect"] = dict(intent=ref,issued=False,forecast=forecast,
                dependencies=row["refs"],parameters=digest([request["tool"],intent["args"]]))
        if snap.get("desktop_input") and request["tool"] in snap["tools"]:
            from . import desktop_input
            # The named site belonged to the earlier picture. Bind the old
            # resolved pixels and show them explicitly before any confirmation.
            offered = desktop_input.render(request["tool"],intent["args"])
            snap["data"]["原意向"] = dict(未执行的输入=offered,预期=request.get("expect"),
                     原活动=row["activity"],距今秒=round((now-row["at"])/1e6,2))
            if (snap.get("prospect",{}).get("forecast") and "anchors" in row
                    and desktop_input.can_offer(snap,request["tool"],intent["args"])):
                snap["confirmation"] = dict(intent=ref,tool=request["tool"],
                                           args=intent["args"],anchors=row["anchors"])
            return
        snap["data"]["原意向"] = dict(自己的未派发意向=request["tool"],参数=a.clean(
            canonical(intent["args"]),440),预期=request.get("expect"),原活动=row["activity"],
            距今秒=round((now-row["at"])/1e6,2))

    def review_hearing(self,closed=False):
        """Bind reinspection to the original samples, never a new sound."""
        job = getattr(self,"rehearing",None)
        if not job:
            return
        now = stamp()
        current = all(self.log.history.available(k,now) for k in (job.ref,job.author))
        result = job.take(closed or not current)
        if not result:
            return
        detail = result["result"]
        ref = detail.get("区间依据")
        if ref and not self.log.history.available(ref,now):
            current = False
        state = ("retired" if not current else "reviewed" if ref else detail.get("reason","unavailable"))
        info = dict(kind="auditory_review",source=job.ref,author=job.author,
                    review=job.intent["effect"],at=now,status=state)
        if current and ref:
            info["reading"] = ref
        with self.db:
            transaction(self.db)
            parents = [job.author,job.ref]+([ref] if ref else [])
            uid = self.persist("hearing",a.LANGUAGE,info,parents if current else [],
                               kind="derived" if current else "receipt")
        self.rehearing = None
        if current and ref and not closed:
            self.notify("sound",uid)

    def revise(self,work,request,refs):
        """A thought or an empty update never passes through the effect slot."""
        now = stamp()
        if work.snapshot["control"]!=self.control_version or any(
                not self.log.history.available(r,now) for r in refs):
            return self.end(work,"cancelled","basis_revised")
        ref = "reflection:"+work.uid
        try:
            records = self.theories.draft(self.log.history,request,work.snapshot,ref,now)
        except (ValueError,TypeError,KeyError) as exc:
            return self.repair(work,str(exc))
        changed = bool(records or request.get("uptake") or request.get("done") or request.get("attend") or "revisit_s" in request or any(
            k in request for k in a.TEXT+("interruptible",)))
        initial = self.activities.get()
        # An empty update can still release a legacy watch once its due
        # event has been observed. It cannot create a fictitious activity.
        state = None
        if changed or (initial and initial.get("watch") and
                       initial["watch"]["bound"] in self.seen):
            state = self.activities.reflect(request,ref,now)
        # Prose is a private reflection, not an instruction to switch activity.
        kind = "reflection" if changed or request.get("prose") else "no_change"
        body = dict(kind=kind,turn=work.uid,request=request,refs=refs,
                    cursor=work.snapshot["history"],source=self.revision,
                    control=work.snapshot["control"],produced=now,
                    activity=state["id"] if state else self.activities.current)
        if work.semantic:
            body.update(semantic_ref=work.semantic,read_version=work.neural["version"])
        listening = None
        if work.attention:
            if work.middle:
                from . import av_listen
                listening = av_listen.attend(self.log,work.attention,self.eye.stream,ref,
                                              busy=self.rehearing is not None)
            body["attention"] = work.attention
        if work.middle:
            body["premises"] = work.snapshot.get("premises",[])
        if request.get("uptake"):
            body["uptake"] = {work.snapshot["delta_refs"][k]:v
                                for k,v in request["uptake"].items()}
        if max(len(canonical(x).encode()) for x in (body,state))>8192:
            return self.repair(work,"记录过长，请只保留有变化的简短内容")
        with self.db:
            transaction(self.db)
            version = self.resident.generation if self.resident else None
            self.log.record(ref,a.INNER,body,[work.uid],exhibit=dict(mental=kind))
            reappraisal.write(self.log,ref,body,work.snapshot)
            self.theories.publish(self.log,records)
            if self.resident and self.resident.generation!=version:
                reader = self.resident
                self.persist("revision","resident-revision/1",dict(kind="invalidation",
                    state=reader.status(),invalidated=attachment(self.db,canonical(dict(
                    suppressed=sorted(reader.banned),affected_training=sorted(reader.invalidated),
                    resolution="pooled write withheld; training influence not erased")).encode())),
                    [ref])
            if state:
                self.persist("activity",a.VERSION,state,[ref])
        if listening:
            self.rehearing = listening
        self.revisions[kind] += 1
        self.experiences.annotate(ref,body)
        self.associations.accept(ref,body)
        self.through = body["cursor"]
        if state:
            self.activities.put(state)
        self.attempts = 0
        self.problem = None
        self.end(work,kind)

    def prepare(self,work,request,args,refs,pointing=None):
        if self.order is not None:
            raise RuntimeError("effect lease already held")
        now = stamp()
        tool = request["tool"]
        ref = "proposal:"+work.uid
        effect = "effect:"+digest([work.uid,request,self.control_version,self.log.tail])
        state = self.activities.prepare(request,ref,now,effect)
        body = dict(kind="proposal",turn=work.uid,request=request,refs=refs,
                    cursor=work.snapshot["history"],source=self.revision,scope=work.snapshot["scope"],
                    bound_arguments=digest([work.snapshot["scope"],tool,args]),effect_args=args,
                    work_seconds=round((now-work.snapshot["when"])/1e6,4),
                    control=work.snapshot["control"],activity=state["id"],produced=now,planned=effect)
        if work.semantic:
            body.update(semantic_ref=work.semantic,read_version=work.neural["version"])
        order = dict(kind="prepared",id=effect,proposal=ref,activity=state["id"],version=state["revision"],
                     tool=tool,args=args,refs=refs,scope=work.snapshot["scope"],control=body["control"],
                     owner=self.epoch,prepared=now,before=self.eye.last_condition["uid"]
                     if self.eye.last_condition else None)
        if work.attention:
            body["attention"] = work.attention
        if work.middle:
            from .desktop_input import WIRE
            body["premises"] = work.snapshot.get("premises",[])
            order.update(contract=WIRE,beliefs=work.snapshot.get("beliefs",{}),
                         focus=work.snapshot.get("focus"))
            if work.snapshot.get("recalled"):
                order["recall_basis"] = work.snapshot["material"]
        if (work.snapshot.get("motor")==pointer.MOTOR and tool in ("mouse","keys")
                and (work.snapshot.get("coverage") or {}).get("live") and not args.get("photo")):
            order["feedback"] = "stream/1"
        if pointing is not None:
            order["anchor"] = pointing
        if work.snapshot.get("prospect"):
            order["prospect"] = work.snapshot["prospect"]
            body["prediction"] = digest(order["prospect"])
        forecast = None if order.get("feedback") else self.practice.plan(work.snapshot,request,args,now)
        if forecast:
            order["vision"] = forecast
        if max(len(canonical(x).encode()) for x in (order,body,state))>8000:
            return self.repair(work,"提案超过提交容量")
        # Keep the original model answer even if a control or scope change
        # makes the resulting plan ineligible to execute.
        with self.db:
            transaction(self.db)
            self.log.record(ref,a.ACTOR,body,[work.uid],exhibit=dict(tool=tool,actor=MODEL))
            reappraisal.write(self.log,ref,body,work.snapshot)
            self.persist("activity",a.VERSION,state,[ref])
            self.persist("prepare",a.CONTROL,order,kind="receipt",exhibit=dict(prepared=effect))
        self.activities.put(state)
        self.order = order
        self.through = body["cursor"]
        self.associations.accept(ref,body)
        self.decisions[tool] += 1
        self.experiences.annotate(ref,body)
        self.project_after = self.log.last_audit
        self.attempts = 0
        self.problem = None
        self.end(work,"proposed")

    def check(self,order):
        if self.paused() or order["control"]!=self.control_version or order["owner"]!=self.epoch:
            return "control_changed"
        task = self.activities.get()
        if not task or task["id"]!=order["activity"] or task["revision"]!=order["version"]:
            return "activity_changed"
        if self.permit()!="admit":
            return "resource_or_time_limit"
        now = stamp()
        bound = order.get("prospect",{})
        if order.get("contract"):
            # Recheck the exact argument version at the last dispatch fence.
            proposal = self.log.read(order["proposal"])
            if (not bound or bound.get("parameters")!=digest([order["tool"],order["args"]])
                    or proposal.get("prediction")!=digest(bound)
                    or order["id"]!=proposal["planned"] or bound.get("made",0)>order["prepared"]):
                return "prediction_mismatch"
        if order.get("recall_basis"):
            from .native_memory import read_blob
            material = read_blob(self.log,order["recall_basis"])
            if any(not self.log.history.available(i,now) for i in material["dependencies"]):
                return "revised_recollection"
        if order.get("beliefs") and not self.theories.sync(self.log.history).knowledge.valid(
                self.log.history,order["beliefs"],now):
            return "revised_explanation"
        if self.resident and bound.get("forecast"):
            state = bound["forecast"]["as_of"]
            if state["version"]!=self.resident.release.version or state["generation"]!=self.resident.generation:
                return "revised_prediction"
        if any(not self.log.history.available(ref,now) for ref in
               [*order["refs"],*bound.get("dependencies",[])]):
            return "source_revised"
        try:
            if order["tool"] not in self.slot.tools:
                return "tool_unavailable"
            if order["tool"] in ("mouse","keys"):
                targets = [order["anchor"]] if order["tool"]=="mouse" else order["anchor"]
                if self.pointer_uncertain or any(not self.log.history.available(t["ref"],now)
                                                 for t in targets):
                    return "stale_pointer"
            if order["scope"]!=operations.public_scope(self.slot.bridge):
                return "scope_changed"
            if order["tool"]=="revise" and order["args"]["ref"] not in self.writings:
                return "not_own_note"
            operations.validate(order["tool"],order["args"])
        except (ValueError,OSError):
            return "invalid_or_withdrawn_tool"
        return None

    def release(self):
        order = self.order
        problem = self.check(order)
        if not problem and self.control.projector:
            progress = self.control.projector.status(self.log.last_audit)
            if progress["last_error"]:
                self.service = "projection_error"
                problem = "projection_unavailable"
            elif progress["projected_seq"]<self.project_after:
                return
        view = None
        if not problem and order["tool"]=="listen":
            from .av_listen import prepare
            try:
                view = prepare(self.log,order["args"]["ref"],self.eye.stream)
            except (KeyError,TypeError,ValueError) as exc:
                problem = a.clean(str(exc),120)
        if not problem and order["tool"]=="inspect":
            try:
                view = visuals.active_view(self.log,order["args"]["ref"],order["args"].get("box"))
            except (KeyError,ValueError,TypeError,IndexError) as e:
                problem = a.clean(str(e),170)
        if not problem:
            problem = self.check(order)
        if problem:
            return self.receive(dict(effect=order["id"],tool=order["tool"],status="rejected",
                              result=dict(reason=problem),actual_start=None,actual_end=None,
                              picture=None,source="precondition",cost=None))
        issued = dict(order,kind="issued",issued=stamp())
        with self.db:
            transaction(self.db)
            self.persist("issue",a.CONTROL,issued,kind="receipt",exhibit=dict(issued=order["id"]))
        self.order = issued
        self.slot.submit(issued,self.log.history,view)
        self.control.project()

    def receive(self,report):
        order = self.order
        if order is None or report["effect"]!=order["id"] or report["tool"]!=order["tool"]:
            raise ValueError("unbound result")
        when = stamp()
        key = "receipt:"+report["effect"]
        proposal = self.log.read(order["proposal"])["request"]
        if self.log.history.read(key):
            raise ValueError("already settled")
        picture = report.pop("picture",None)
        outcome = dict(report,order=order["proposal"],arrived=when,before=order["before"],
                       after=self.eye.last_condition["uid"] if self.eye.last_condition else None,
                       attribution="concurrent changes unassigned")
        if order.get("prospect"):
            outcome["prediction"] = digest(order["prospect"])
            outcome["intent"] = order["prospect"]["intent"]
            if order["prospect"].get("semantic"):
                outcome["semantic_prediction"] = order["prospect"]["semantic"]
            forecast = order["prospect"].get("forecast")
            if forecast:
                outcome["expected"] = dict(view=forecast["scene"],at=forecast["at"],
                                           change=forecast["p"],device=forecast["device"],
                                           delay=forecast["delay"])
        note = None
        with self.db:
            transaction(self.db)
            if picture:
                try:
                    outcome["picture"] = visuals.store(self.db,picture)
                    if picture.get("layer"):
                        outcome["picture"]["layer"] = visuals.av_pointer_view.store(
                            self.db,picture,outcome["result"])
                except (KeyError,TypeError,ValueError):
                    outcome.pop("picture",None)
                    outcome["status"] = "unknown" if order["tool"] in ("mouse","keys") else "failed"
                    outcome["result"]["reason"] = "corrupt_frame"
            if "expected" in outcome:
                from .resident_cursor import result_of
                outcome["measured"] = result_of(outcome)
            if len(canonical(outcome).encode())>7800:
                # Keep the complete raw return private, and the compact
                # receipt resolvable even for a large page or directory.
                outcome["full_result"] = attachment(self.db,canonical(outcome["result"]).encode())
                raw = outcome["result"]
                if "sequence" in raw:
                    # Preserve the screen binding and measured end conditions.
                    # The complete private sequence is content-addressed above.
                    from .desktop_input import compact_result
                    outcome["result"] = compact_result(raw)
                else:
                    outcome["result"] = dict(preview=a.clean(canonical(raw),1100),partial=True)
            state = self.activities.receive(order["activity"],proposal,outcome,when,key)
            excluded = {} if state.get("background") else self.excluded_alarms(state)
            if excluded:
                state["already_observed_without_wake"] = excluded
            self.log.record(key,a.REPORT,outcome,kind="receipt",exhibit=dict(
                            settled=order["id"],status=outcome["status"],tool=order["tool"]))
            measurement = self.practice.deliver(order,key,outcome)
            if order["tool"] in operations.WRITES and outcome["status"]=="confirmed":
                args = order["args"]
                note = "note:"+order["id"]
                parents = list(order["refs"]) or [order["proposal"]]
                if order["tool"]=="revise":
                    target = args["ref"]
                    parents = [r for r in parents if r!=target]
                    self.persist("revise",a.CONTROL,dict(kind="retire",replaced=target,by=note),
                                 cuts=[Cut(target)],kind="receipt")
                # The tool receipt attests to saving the note, not to its truth.
                h = self.log.history
                roots = {k for p in parents for k in h.roots[p]}
                if len(roots)>54:
                    parents = [order["proposal"]]
                elif len({k for p in parents for k in h.lineage[p]})>96:
                    parents = sorted(roots)
                self.log.record(note,a.MEMORY,dict(title=args.get("title",""),text=args["text"],
                        source=args.get("kind","provisional"),evidence=order["refs"],
                        proposal=order["proposal"],receipt=key),[key,*parents])
            self.persist("activity",a.VERSION,state,[key])
        self.activities.put(state)
        for reason in excluded:
            del self.alarms[reason]
        if note:
            self.writings.append(note)
        self.account(key,outcome)
        if measurement:
            self.practice.remember("seen:"+key,measurement)
        self.order = None
        if outcome["status"]=="unknown":
            self.problem = "上次结果未知。不能盲目重做，先查实。"
        elif outcome["status"]=="partial":
            s = outcome["result"]["sequence"]
            self.problem = ("前 "+str(s["confirmed"])+" 项输入已确认。其余没有派发，后续需看新证据。")
        elif order["tool"] in ("mouse","keys") and outcome["status"]=="failed":
            self.problem = {"navigation_only":"目标不在获准点击的本地窗口中。可以移动或观察。",
                            "keyboard_scope":"焦点窗口不接受这次键盘输入。",
                            "target_changed":"目标外观或位置已变，需要新的观察。"}.get(
                                 outcome["result"].get("reason"),"本次输入未执行")
        if outcome["status"]=="confirmed" and order.get("feedback")=="stream/1":
            # Continue the activity without announcing a new external fact.
            self.notify("activity")
        elif outcome["status"]!="confirmed" or order["tool"] not in a.REST:
            self.notify("receipt",key)
        if self.intent:
            self.notify("intention",self.intent)
        self.control.project()

    def pump(self):
        """Never wait on a model, tool, training job or projection here."""
        self.observe_pause()
        if getattr(self,"rehearing",None):
            self.review_hearing(closed=self.paused())
        self.clock()
        self.service_change()
        if self.order is not None:
            if self.paused():
                self.slot.cancel()
            if self.order["kind"]=="prepared":
                self.release()
            else:
                report = self.slot.take()
                if report is not None:
                    self.receive(report)
            # A stream input has no separate feedback image. Starting the
            # next snapshot before its acknowledgement sees the old cursor
            # and makes *any* resulting input ineligible. Keep ingesting
            # AV, and leave independent operations concurrent as before.
            if self.order and (self.order["kind"]=="prepared" or
                    self.order.get("feedback")=="stream/1" and self.active is None):
                return
        work = self.active
        if work is not None:
            elapsed = time.monotonic()-self.channel.start
            if self.paused():
                self.interrupt("paused")
            if elapsed>=min(1500.,self.budget-self.wall):
                self.interrupt("computation_limit")
            if work.cancelled and time.monotonic()-work.cancel_at>4:
                if self.channel.child and self.channel.child.poll() is None:
                    self.channel.child.kill()
            value = self.channel.collect()
            if value is not None:
                self.result(work,value)
                self.control.project()
            return
        if (getattr(self,"resident",None) and not getattr(self,"profile",None)
                and self.order is None and not self.paused()):
            transition = self.resident.readout(self.log)
            if transition:
                with self.db:
                    transaction(self.db)
                    self.persist("transition","resident-release/1",transition,kind="receipt")
        if self.paused() or not self.running or not (self.alarms or self.requests):
            return
        if not self.caught_up and not self.requests and time.monotonic()-self.live_since<15.:
            return
        if time.monotonic()<self.next_try:
            return
        if self.attempts>2:
            self.attempts = 0
        reason = self.permit()
        if reason!="admit":
            if self.service!=reason:
                self.service = reason
                with self.db:
                    transaction(self.db)
                    self.persist("resource",a.CONTROL,dict(kind="resource",state=reason,at=stamp()),
                                 kind="receipt")
                self.control.project()
            self.next_try = time.monotonic()+5.
            return
        self.begin()
        self.control.project()

    def close(self):
        try:
            self.interrupt("controller_stop")
            self.review_hearing(closed=True)
            self.slot.cancel()
            if self.active:
                # The worker may still have the final sampled token. Drain a
                # cooperative interrupt before losing its private receipt.
                pending = self.active
                receipt = None
                if pending.middle and pending.stage=="plan":
                    receipt = self.channel.drain(4.)
                    if receipt is None:
                        # Keep the spent time and missing token evidence
                        # explicit even if the worker cannot drain.
                        receipt = dict(error="lost_worker_receipt",cost=None,
                                       wall=time.monotonic()-self.channel.start)
                if receipt is not None:
                    self.result(pending,receipt)
                else:
                    self.end(pending,"interrupted","controller_stop")
                    self.wall += time.monotonic()-self.channel.start
            if self.order and self.order["kind"]=="prepared":
                self.recover_effect()
            report = self.slot.close()
            if report is not None:
                self.receive(report)
            with self.db:
                transaction(self.db)
                self.persist("exit",a.CONTROL,dict(kind="stop",epoch=self.epoch,at=stamp(),
                        model_s=self.wall,total=self.cost_start.until_now().__dict__,
                        prior=self.log.tail,pending=self.order["id"] if self.order else None),kind="receipt")
        finally:
            self.channel.close()
