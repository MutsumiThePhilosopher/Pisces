"""Strict DeepSeek Chat Completions decoder. No execution while a message is incomplete."""
from __future__ import annotations

import hashlib
import re

from ... import meter
from ...codec import fields, hashed, one, parse, public_data, require
from ..journal import integer
from ..ledger import usage

HOST="api.deepseek.com"
ROUTE="/chat/completions"
MODELS=("deepseek-flash","deepseek-v4-pro")
WIRE=2*1024**2
# Long SSE has many small events. This never widens a field, frame, tool or input.
LONG_WIRE=12*1024**2
# A separate transport class for the explicitly metered 50k stream.
# This doesn't change any legacy response, text field or tool limit.
PAIRED_WIRE=40*1024**2
MAX_RESULT=meter.OUTPUT_FRAME
MAX_ARGS=meter.OUTPUT_FRAME
MAX_TOOLS=4
TOOLS={
    "memory_read":("Read a saved mem entry or list IDs and versions.",
                   "memory","index or one memory ID. Pass next unchanged for another page. Optional @offset,count in items or Unicode characters."),
    "world_query":("Query this identity's H01 World by entity.","entity","H01 entity ID"),
    "sandbox_job":("Propose one staged local Bash block.","code","Bash without Markdown fences"),
}


# These are semantic refusals of a completely received proposal. None can
# stand for an interrupted transport, a duplicate, or a metering failure.
TOOL_ERRORS=frozenset(("unknown_tool","argument","memory_id","arguments","object",
                       "missing_field","unexpected_field","invalid_json","json_size",
                       "duplicate_key","name","tool_kind","tool_index","duplicate_tool"))


def correctable(receipt):
    p=receipt.get("protocol") or {}
    u=receipt.get("usage") or {}
    return bool(receipt.get("provider")=="deepseek" and receipt.get("state")=="rejected"
                and receipt.get("reason") in TOOL_ERRORS and p.get("tail")=="tool_calls"
                and (p.get("counts") or {}).get("calls",0)>0 and receipt.get("activity_hash")
                and receipt.get("calls")==1 and receipt.get("retries")==0
                and receipt.get("remote_end") and receipt.get("harness_end")
                and u.get("out_tok",0)>0 and u.get("in_tok",0)>0 and "cached" in u
                and u["cached"]+u.get("uncached",-1)==u["in_tok"])


def definitions():
    return [dict(type="function",function=dict(name=key,description=help_text,
        parameters=dict(type="object",properties={arg:dict(type="string",description=doc)},
                        required=[arg],additionalProperties=False)))
        for key,(help_text,arg,doc) in TOOLS.items()]


def ident(v):
    require(type(v) is str and re.fullmatch("[a-zA-Z0-9_-]{1,128}",v),"protocol_id")
    return v


def selector(value):
    match=re.fullmatch(r"([a-zA-Z0-9_-]{1,96})(?:@([0-9]{1,8}),([0-9]{1,8})(?:,([0-9a-f]{64}))?)?",value)
    require(match,"memory_id")
    name,offset,count,version=match.groups()
    return (name,integer(int(offset or 0),0,meter.FIELD),
            integer(int(count or meter.FIELD),1,meter.FIELD),version)


def proposal(call):
    fields(call,("id","type","function"))
    ref=ident(call["id"])
    require(call["type"]=="function","tool_kind")
    fn=fields(call["function"],("name","arguments"))
    kind=one(fn["name"],TOOLS,"unknown_tool")
    arg=TOOLS[kind][1]
    require(type(fn["arguments"]) is str,"arguments")
    data=fields(parse(fn["arguments"],MAX_ARGS),(arg,))
    value=public_data(data[arg])
    require(type(value) is str and value.strip() and "\0" not in value,"argument")
    if kind=="memory_read":
        selector(value)
    if kind=="world_query":
        from ...codec import name
        name(value)
    return dict(id=ref,name=kind,value=value)


def metering(u):
    if u is None:
        return None
    require(type(u) is dict, "usage")
    x = {dst:integer(u[src]) for src,dst in
         (("prompt_tokens","in_tok"),("completion_tokens","out_tok"),("prompt_cache_hit_tokens","cached"),
          ("prompt_cache_miss_tokens","uncached"),("prompt_cache_write_tokens","cache_write")) if src in u}
    extra=u.get("completion_tokens_details") or {}
    if "reasoning_tokens" in extra:
        x["think_tok"]=integer(extra["reasoning_tokens"])
    detail=u.get("prompt_tokens_details") or {}
    if "cached_tokens" in detail:
        cached=integer(detail["cached_tokens"])
        require(x.setdefault("cached",cached)==cached,"usage_cache")
    if "total_tokens" in u and {"in_tok","out_tok"}<=x.keys():
        require(integer(u["total_tokens"])==x["in_tok"]+x["out_tok"],"usage_total")
    return usage(x)


def metered_limit(receipt,receive):
    """A fully reported end, never a usable proposal or a retry permit."""
    u=receipt.get("usage") or {}
    tail=(receipt.get("protocol") or {}).get("tail")
    return (receipt.get("state")=="rejected" and receipt.get("remote_end")
            and receipt.get("harness_end") and receipt.get("calls")==1
            and receipt.get("retries")==0 and u.get("in_tok",0)>0
            and "cached" in u and u["cached"]+u.get("uncached",-1)==u["in_tok"]
            and ((receipt.get("reason")=="incomplete_length" and tail=="length"
                  and 0<u.get("out_tok",0)<=receive) or
                 (receipt.get("reason")=="output_limit" and tail in ("stop","tool_calls","length")
                  and u.get("out_tok",0)>receive)))


class Decoder:
    """Streaming frames are private until [DONE] plus a clean transport end.

    Duplicate text fragments can be legitimate. Preserve their bytes, but
    do not grant an inactivity extension for repeated identical frames.
    """
    def __init__(self,model,stream,progress,*,long_stream=False,paired_stream=False):
        require(type(long_stream) is bool and (not long_stream or stream and model=="deepseek-flash"),
                "long_stream")
        require(type(paired_stream) is bool and (not paired_stream or long_stream),"paired_stream")
        self.wire_limit=PAIRED_WIRE if paired_stream else LONG_WIRE if long_stream else WIRE
        self.frame_limit=131072 if paired_stream else 32768
        self.model=one(model,MODELS)
        self.stream=stream
        self.progress=progress
        self.buffer=bytearray()
        self.lines=[]
        self.n=0
        self.fingerprint=None
        self.id=None
        self.sha=hashlib.sha256()
        self.usage=None
        self.tail=None
        self.done=False
        self.eof=False
        self.role=False
        self.opaque=False
        self.null_content=False
        self.parts={"content":[],"reasoning_content":[]}
        self.calls={}
        self.seen=set()
        self.size=dict(content=0,reasoning=0,tool=0)
        self.frames=0

    def note(self,kind,raw,subject=""):
        b=raw.encode()
        self.size[kind]+=len(b)
        require(self.size[kind]<=MAX_RESULT,"field_limit")
        key=hashed([kind,subject,raw])
        if raw.strip() and key not in self.seen:
            self.seen.add(key)
            self.progress(kind,self.size[kind])

    def feed(self,chunk):
        require(type(chunk) is bytes and chunk and not self.eof,"stream_chunk")
        self.n+=len(chunk)
        require(self.n<=self.wire_limit,"body_limit")
        self.sha.update(chunk)
        self.buffer.extend(chunk)
        if self.stream:
            while True:
                offset=self.buffer.find(b"\n")
                require((offset if offset>=0 else len(self.buffer))<=WIRE,"line_limit")
                if offset<0:
                    break
                value=bytes(self.buffer[:offset]).removesuffix(b"\r")
                del self.buffer[:offset+1]
                if value.startswith(b":"):
                    continue
                if value==b"":
                    if not self.lines:
                        continue
                    raw=b"\n".join(self.lines)
                    self.lines.clear()
                    if raw==b"[DONE]":
                        require(not self.done and self.tail is not None,"missing_finish")
                        self.done=True
                    else:
                        require(not self.done,"after_done")
                        self.frame(parse(raw,WIRE))
                else:
                    require(value.startswith(b"data:") and len(self.lines)<256,"sse_field")
                    self.lines.append(value[5:].removeprefix(b" "))

    def finish(self):
        require(not self.eof,"repeat_end")
        if not self.stream:
            self.frame(parse(bytes(self.buffer),WIRE))
            self.buffer.clear()
            self.done=True
        require(self.done and self.tail and not self.lines and not self.buffer.strip(),"missing_tail")
        self.eof=True

    def frame(self,frame):
        self.frames+=1
        require(self.frames<=self.frame_limit and not self.tail,"frame_sequence")
        fields(frame,("id","model","object","choices"),("created","system_fingerprint","usage",
                                                       "service_tier"))
        require(frame["model"]==self.model and frame["object"]==(
                "chat.completion.chunk" if self.stream else "chat.completion"),"model_or_protocol")
        value=ident(frame["id"])
        if not self.id:
            self.id=value
            self.fingerprint=frame.get("system_fingerprint")
        require(self.id==value and self.fingerprint==frame.get("system_fingerprint"),"mixed_completion")
        choices=frame["choices"]
        require(type(choices) is list and len(choices)==1,"choice_count")
        kind="delta" if self.stream else "message"
        choice=fields(choices[0],("index",kind,"finish_reason"),("logprobs",))
        integer(choice["index"],0,0)
        item=fields(choice[kind],(),("role","content","reasoning_content","tool_calls"))
        if "role" in item and item["role"] is not None:
            require(item["role"]=="assistant" and not self.role,"assistant_scope")
            self.role=True
        for k,dst in [("content","content"),("reasoning_content","reasoning")]:
            if item.get(k) is not None:
                require(type(item[k]) is str,"text_delta")
                self.note(dst,item[k])
                self.parts[k].append(item[k])
                self.opaque |= k=="reasoning_content"
        items=item.get("tool_calls")
        if items is not None:
            require(type(items) is list and len(items)<=MAX_TOOLS,"call_list")
            for i,tool in enumerate(items):
                if self.stream:
                    fields(tool,("index",),("id","type","function"))
                    i=integer(tool["index"],0,MAX_TOOLS-1)
                else:
                    fields(tool,("id","type","function"))
                slot=self.calls.setdefault(i,dict(id=None,type=None,name=None,arguments=[]))
                for k in ("id","type"):
                    if tool.get(k) is not None:
                        require(slot[k] is None,"tool_id_repeated")
                        slot[k]=ident(tool[k])
                        self.note("tool",slot[k],str(i)+k)
                f=fields(tool.get("function",{}),(),("name","arguments"))
                if f.get("name") is not None:
                    require(slot["name"] is None,"function_repeated")
                    slot["name"]=ident(f["name"])
                    self.note("tool",slot["name"],str(i)+"name")
                if f.get("arguments") is not None:
                    require(type(f["arguments"]) is str,"argument_delta")
                    slot["arguments"].append(f["arguments"])
                    self.note("tool",f["arguments"],str(i))
        if choice["finish_reason"] is not None:
            self.tail=one(choice["finish_reason"],("stop","tool_calls","length","content_filter",
                                                   "insufficient_system_resource"),"finish_reason")
        if frame.get("usage") is not None:
            require(self.tail and self.usage is None,"usage_order")
            self.usage=metering(frame["usage"])

    def accepted(self,tools):
        require(self.eof and self.role,"incomplete_completion")
        require(self.tail in ("stop","tool_calls"),"incomplete_"+self.tail)
        require((self.tail=="tool_calls")==bool(self.calls) and (tools or not self.calls),
                "unrequested_tool")
        text=public_data("".join(self.parts["content"]))
        require(self.calls or text.strip(),"empty_response")
        message=dict(role="assistant",content=text)
        actions=[]
        if tools:
            require(self.opaque,"opaque_field_missing")
            message["reasoning_content"]="".join(self.parts["reasoning_content"])
        if self.calls:
            require(set(self.calls)==set(range(len(self.calls))),"tool_index")
            for i in range(len(self.calls)):
                part=self.calls[i]
                call=dict(id=part["id"],type=part["type"],function=dict(name=part["name"],
                          arguments="".join(part["arguments"])))
                item=proposal(call)
                require(all(a["id"]!=item["id"] for a in actions),"duplicate_tool")
                actions.append(item)
                message.setdefault("tool_calls",[]).append(call)
        return message,tuple(actions)

    def diagnostic(self):
        return dict(counts=dict(**self.size,frames=self.frames,calls=len(self.calls)),
                    wire_bytes=self.n,tail=self.tail if self.eof else "incomplete",
                    result=self.sha.hexdigest(),usage_basis="response")
