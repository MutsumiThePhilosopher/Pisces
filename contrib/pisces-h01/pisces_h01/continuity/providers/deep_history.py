"""Volatile, same-provider protocol history. Never deserialize it from native memory or a model."""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib

from ...codec import canonical, fields, hashed, one, parse, public_data, require
from ..journal import integer
from ... import meter
from ..capacity import flash_size
from . import increment
from .native_history import native_delta
from .deep_wire import MODELS, definitions, proposal

BASE="""Runtime input uses JSON. Each user frame follows the preceding confirmed input.
The last item gives the current state. In a delta, unchanged lists the fields
inherited at the same path from the previous state. A prior_index reuses that entry of the
preceding list (zero-based). prior_exchange also includes the paired input from
the preceding deltas. Other omitted fields no longer apply."""
TOOLS="""API calls use the declared function names with JSON arguments. For sandbox_job.code
send raw Bash instead of fenced text. A successful run-ending block skips later calls
in that batch. Tool messages are ordered receipts for the corresponding call IDs.
Start with the latest relevant evidence and the tools listed in the current frame.
Use read-only checks to resolve a concrete uncertainty. If one necessary fact is still
missing, ask one specific question through the authorized channel. If you can help,
use the simplest authorized action and check its receipt or read back the result.
After a tool failure, use the reported cause before choosing another command. Check
the current effect before retrying an operation that could already have taken effect.
Keep temporary calculations in /tmp. Create or update a lasting file only when it is
a useful deliverable or serves an active commitment. When there is nothing useful to
do, finish the turn without a message or a file that merely records that decision."""


def prompt_for(system,enabled):
    return "\n\n".join([BASE,*([TOOLS] if enabled else []),system])


def user_frame(segment,after,through,messages):
    return canonical(dict(segment=segment,after=after,through=through,input=messages))


def payload(model,effort,receive,messages,*,stream,enabled):
    request=dict(model=model,thinking=dict(type="enabled"),reasoning_effort=effort,
                 max_tokens=receive,messages=messages,stream=stream)
    if stream:
        request["stream_options"]=dict(include_usage=True)
    if enabled:
        request["tools"]=definitions()
    return request


def request_body(model,effort,receive,messages,*,stream,enabled):
    return canonical(payload(model,effort,receive,messages,stream=stream,enabled=enabled)).encode()


def scope(packet,version):
    e,m=packet.envelope,packet.manifest
    fields=[version,BASE,TOOLS,definitions(),m.get("withdrawal_version",0),m["domains"],m["system_hash"]]+[e[k] for k in (
        "policy","epoch","grant","identity","model","role","session","generation","thread","mode")]
    drafts=[p for p in m.get("included",()) if p["kind"]=="prior_side_draft"]
    require(len(drafts)<=1,"side_binding")
    if drafts:
        # Bind the unverified draft to the existing transcript scope. The
        # existing cold rollover removes it on revision or omission.
        part=drafts[0]
        fields.append(["prior_side_draft",part["id"],part["refs"],part["hash"]])
    from ..dynamics_view import scope_binding
    lineage=scope_binding(m)
    if lineage:
        fields.append(("h02_source_lineage",lineage))
    return hashed(fields)


def validate(messages,tools,*,require_user=True):
    """Check adjacency, authorization and complete prior assistant messages, including no-tool ones."""
    require(type(messages) is list and 1<len(messages)<=meter.PROTOCOL_ROWS,"history_length")
    pending=[]
    used=set()
    for index,x in enumerate(messages):
        require(type(x) is dict,"message")
        role=x.get("role")
        if not index:
            require(role=="system","system_origin")
        elif pending:
            require(role=="tool" and x.get("tool_call_id")==pending.pop(0),"tool_receipt_order")
        elif role=="assistant":
            require(messages[index-1]["role"] in ("user","tool"),"assistant_order")
        else:
            require(role=="user","message_origin")
        require(type(x.get("content")) is str,"text_only")
        public_data(x["content"].replace("<redacted:card>","[MASKED_CARD]"))
        if role=="assistant" and tools:
            fields(x,("role","content","reasoning_content"),("tool_calls",))
            require(type(x["reasoning_content"]) is str,"history_incomplete")
            for call in x.get("tool_calls",[]):
                item=proposal(call)
                require(item["id"] not in used,"tool_reuse")
                used.add(item["id"])
                pending.append(item["id"])
        elif role=="tool":
            fields(x,("role","tool_call_id","content"))
        else:
            fields(x,("role","content"))
    if require_user:
        require(not pending and messages[-1]["role"]=="user","history_open")
    return tuple(pending)


def inspect(body,profile,*,stream,enabled,max_tokens,effort):
    """Actual outgoing bytes, rechecked by the adapter and the independent HTTPS service."""
    data=fields(parse(body,profile.wire_bytes),("model","messages","max_tokens","stream",
           "reasoning_effort","thinking"),("stream_options","tools"))
    require(one(data["model"],MODELS)==profile.model and data["thinking"]=={"type":"enabled"}
            and data["reasoning_effort"]==one(effort,profile.efforts) and data["stream"] is stream
            and integer(data["max_tokens"],1,profile.max_output)==max_tokens,"egress_policy")
    require((stream and data.get("stream_options")==dict(include_usage=True)) or
            (not stream and "stream_options" not in data),"stream_options")
    require((enabled and profile.mode=="tools" and data.get("tools")==definitions())
            or (not enabled and "tools" not in data),"tool_manifest")
    validate(data["messages"],enabled)
    if profile.target:
        require(flash_size(profile,data)["fits"],"provider_input_limit")
    require(canonical(data).encode()==body,"unclassified_bytes")
    return hashlib.sha256(body).hexdigest()


def summary(messages):
    assistants=[m for m in messages if m["role"]=="assistant"]
    return dict(messages=len(messages),assistants=len(assistants),
                with_calls=sum(bool(m.get("tool_calls")) for m in assistants),
                opaque_fields=sum("reasoning_content" in m for m in assistants),
                opaque_bytes=sum(len(m.get("reasoning_content","").encode()) for m in assistants),
                tools=sum(m["role"]=="tool" for m in messages),hash=hashed(messages))




def world_bindings(manifest):
    """Selected workspace coordinates, not all observations in model text."""
    included=manifest.get("included",())
    if not any(part["kind"]=="image_workspace" for part in included):
        return {}
    refs={}
    for part in included:
        if part["kind"]=="image_workspace":
            refs.update((x["id"],x["ref"]) for x in part.get("native_cards",()))
        elif part["kind"]=="broadcast" and not part.get("historical"):
            refs[part["id"]]=part["refs"][0]
    return refs


def world_live(gate, refs, envelope=None, *, retained=False):
    if not refs:
        return True
    if getattr(gate,"compiler",None) is None or gate.compiler.workspace is None:
        return False
    if getattr(getattr(gate,"cfg",None),"common_projection",False):
        from ..common_workspace import published_world_live
        return published_world_live(gate.compiler.workspace,envelope,refs)
    from ..self_model import output_notice_current
    j=gate.j
    with j._mutex:
        for ident, ref in refs.items():
            row=j.get("workspace",ident)
            if not row or row.ref!=ref:
                return False
            if row.data.get("listing"):
                from ..workspace import same_listing
                if not same_listing(j,row.data):
                    return False
                # Only a previously delivered immutable listing may stay in
                # its exact prefix. New input still needs a live board card.
                if retained and envelope and envelope.get("role")=="monolith" and (
                        envelope.get("grant")==j.grant and envelope.get("epoch")==j.epoch):
                    continue
            if not gate.compiler.workspace.alive(row,ident):
                return False
            if not output_notice_current(gate, row.data["content"]):
                return False
    return True


@dataclass
class Transcript:
    bound: str
    expiry: float
    tools: bool
    domains: tuple
    sequence: int
    messages: list=field(default_factory=list,repr=False)
    pending: tuple=()
    anchor: str|None=None
    previous: list=field(default_factory=list)
    segment: str|None=None
    watermark: int=0
    origin: str|None=None
    timer: object=None
    native_versions: dict=field(default_factory=dict,repr=False)
    tool_versions: dict=field(default_factory=dict,repr=False)
    age_limit: float|None=None
    cached: int|None=None
    last_tokens: int|None=None
    withdrawal_version: int=0
    recall_sources: dict=field(default_factory=dict,repr=False)
    recall_claims: dict=field(default_factory=dict,repr=False)
    recall_intentions: dict=field(default_factory=dict,repr=False)
    world_sources: dict=field(default_factory=dict,repr=False)
    note_actions: set=field(default_factory=set,repr=False)

    def recall_live(self,journal,*,pending=()):
        from ..threads import image_recall_live, note_actions_live
        return not (self.recall_sources or self.note_actions) or (journal is not None and
            image_recall_live(journal,self.domains,self.recall_sources,self.recall_claims,self.recall_intentions,
                              pending=pending) and note_actions_live(journal,self.note_actions,pending))

    def delta(self,packet,native):
        e=packet.envelope
        entries=native["messages"][:-1]
        # Both native backends use the same exact cursor. Only the wide
        # protocol additionally tracks the source versions supplied below.
        fresh,checks=native_delta(entries,self.previous,same_segment=e["segment"]==self.segment)
        state=native["messages"][-1]
        versions={}
        stats={}
        if packet.manifest.get("capacity"):
            groups=packet.manifest.get("native_versions")
            if groups:
                fresh,versions,stats=increment.native_delta(entries,groups,self.native_versions,
                                                            self.tool_versions)
            if self.messages:
                before=increment.read(increment.confirmed(self.messages))
                after=increment.read(state)
                state=increment.write(increment.state_delta(before,after))
                require(increment.state_apply(before,state)==after,"delta_loss")
        text=user_frame(e["segment"],self.watermark,e["seq"],fresh+[state])
        prompt=prompt_for(native["system"],self.tools)
        prefix=self.messages or [dict(role="system",content=prompt)]
        require(not self.pending and prefix[0]["content"]==prompt,"history_scope")
        if self.messages:
            require(self.anchor==hashed(prefix),"history_changed")
        return prefix+[dict(role="user",content=text)],(checks,versions,stats)

    def commit(self,packet,entries,checks,response):
        e=packet.envelope
        complete=entries+[response]
        pending=validate(complete,self.tools,require_user=False)
        self.anchor=hashed(complete)
        self.messages=complete
        self.pending=pending
        self.origin=e["request"]
        self.segment=e["segment"]
        self.watermark=e["seq"]
        self.withdrawal_version=packet.manifest.get("withdrawal_version",0)
        for part in packet.manifest.get("included",()):
            if part["kind"]=="native":
                self.note_actions.update(part.get("note_actions",()))
            if part["kind"]=="workset" and part.get("bound_note"):
                self.recall_sources[part["refs"][0]]=e["thread"]
            if part["kind"]=="shared_working_memory" and part["view"].get("bound_note"):
                self.recall_sources[part["view"]["work_ref"]]=part["view"]["thread"]
            if part["kind"]=="image_workspace":
                self.recall_sources.update(part.get("recall_sources",part.get("recalls",{})))
                self.recall_claims.update(part.get("recall_claims",{}))
                self.recall_intentions.update(part.get("recall_intentions",{}))
        self.world_sources.update(world_bindings(packet.manifest))
        self.previous,self.native_versions,_=checks

    def receipts(self,request,rows,*,note_actions=()):
        require(self.tools and self.origin==request and self.pending and self.anchor==hashed(self.messages)
                and tuple(v["tool_call_id"] for v in rows)==self.pending,"feedback_scope")
        updated=self.messages+rows
        require(not validate(updated,True,require_user=False),"feedback_incomplete")
        versions={}
        for row,call in zip(rows,self.messages[-1]["tool_calls"],strict=True):
            key=row["tool_call_id"]
            item=proposal(call)
            versions[key,"user"]=hashlib.sha256(row["content"].encode()).hexdigest()
            if item["name"]=="sandbox_job":
                versions[key,"assistant"]=hashed(item["value"])
        self.tool_versions.update(versions)
        self.note_actions.update(note_actions)
        self.messages=updated
        self.anchor=hashed(updated)
        self.pending=()

    def clear(self):
        self.messages=[]
        self.previous=[]
        self.native_versions.clear()
        self.tool_versions.clear()
        self.recall_sources.clear()
        self.recall_claims.clear()
        self.recall_intentions.clear()
        self.world_sources.clear()
        self.note_actions.clear()
        self.pending=()
        self.anchor=None
        if self.timer:
            self.timer.cancel()
            self.timer=None
