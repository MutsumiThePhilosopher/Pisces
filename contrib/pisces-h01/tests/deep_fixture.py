"""Synthetic HTTP wire. No substitute executor, memory store, context, ledger or dispenser."""
from __future__ import annotations

import json
import uuid

from pisces_h01.codec import canonical
from pisces_h01.continuity.policy import Backend
from pisces_h01.continuity.providers.deepseek import HTTPResult


def profile(mode="tools",calls=15,**kw):
    return Backend("deepseek","deepseek-flash",mode,calls,("synthetic",),
                   **dict(dict(max_output=10000,buffer_seconds=120),**kw))


def call(name,value,tag=None):
    arg=dict(world_query="entity",memory_read="memory",sandbox_job="code").get(name,"argument")
    return dict(type="function",id=tag or uuid.uuid4().hex,function=dict(name=name,
                arguments=canonical({arg:value})))


def chat(body="",*,tools=(),opaque="opaque-marker",stream=True,model="deepseek-flash",
         finish=None,tag=None,terminal=True,include=True,meter=True,completion=83):
    header=dict(id=tag or uuid.uuid4().hex,model=model,created=1800005000,
                object="chat.completion.chunk" if stream else "chat.completion")
    reason=finish or ("tool_calls" if tools else "stop")
    usage=dict(prompt_tokens=142,completion_tokens=completion,total_tokens=142+completion,prompt_cache_hit_tokens=30,
               prompt_cache_miss_tokens=112,prompt_tokens_details=dict(cached_tokens=30),
               completion_tokens_details=dict(reasoning_tokens=62)) if meter else None
    msg=dict(role="assistant",content=body)
    if opaque is not None:
        msg.update(reasoning_content=opaque)
    if tools:
        msg.update(tool_calls=list(tools))
    if not stream:
        return canonical(dict(header,choices=[dict(index=0,message=msg,finish_reason=reason)],
                              usage=usage)).encode()
    result=bytearray()
    def add(delta,last=False):
        c=dict(index=0,delta=delta,finish_reason=reason if last else None)
        frame=dict(header,choices=[c],usage=usage if last else None)
        result.extend(b": keep alive\r\n\r\ndata: "+canonical(frame).encode()+b"\r\n\r\n")
    add(dict(role="assistant",content=""))
    if opaque is not None:
        add(dict(reasoning_content=opaque))
    if body:
        mid=len(body)//2
        add(dict(content=body[:mid]))
        add(dict(content=body[mid:]))
    fragments=[]
    for i,t in enumerate(tools):
        raw=t["function"]["arguments"]
        add(dict(tool_calls=[dict(t,index=i,function=dict(t["function"],arguments=raw[:3]))]))
        fragments.append(dict(index=i,function=dict(arguments=raw[3:])))
    if fragments:
        add(dict(tool_calls=list(reversed(fragments))))
    if terminal:
        add(dict(content=""),True)
    if include:
        result.extend(b"data: [DONE]\n\n")
    return bytes(result)


class HTTP:
    external=False
    def __init__(self,replies):
        self.replies=replies
        self.calls=[]
        self.failure=None

    async def exchange(self,request_id,body,p,options,fence,sent,feed):
        fence()
        request=json.loads(body)
        self.calls.append(request)
        await sent()
        try:
            value=self.replies.pop(0) if type(self.replies) is list else self.replies(self.calls)
            if hasattr(value,"__await__"):
                value=await value
            if isinstance(value,HTTPResult):
                return value
            for i in range(0,len(value),13):
                feed(value[i:i+13])
            return HTTPResult(200)
        except AssertionError as error:
            self.failure=error
            raise

    async def close(self):
        pass
