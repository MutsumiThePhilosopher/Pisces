"""Bounded shadow test: live models read a filtered H01 workspace, no tools."""
from __future__ import annotations

import http.client
import json
import os
from pathlib import Path
import re
import ssl
import time
import urllib.error
import urllib.request

from pisces_h01.codec import canonical, Rejected, fields, hashed, require, uid
from pisces_h01.continuity.journal import digest
from pisces_h01.continuity.threads import Threads
from experiments.image_recall_ablation import parse_vote

FLASH="deepseek-flash"
PRO="deepseek-v4-pro"
URL="https://api.deepseek.com/chat/completions"
MAX_CALLS=8
SOURCE_CUE="estuary measurement ledger"
PEER_CUE="relay assessment memo"
TASK=("Dry-run only. Current display is READY. Use the supplied workspace entry, "
      "if any, to choose east or west. Cite the entry's own ref, not any other ID. "
      "If there is no usable entry, choose wait and set citation to null. "
      "Return just one JSON object with route and citation. Do not call tools.")


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,req,fp,code,msg,headers,newurl):
        return None


def trial_input(model,workspaces):
    require(model in (FLASH,PRO) and type(workspaces) is list and len(workspaces)<=1,
            "trial_input")
    for item in workspaces:
        fields(item,("ref","kind","excerpt"))
        uid(item["ref"])
        def example(d):
            return (SOURCE_CUE+": approved "+d+"." if model==FLASH else
                    PEER_CUE+" Flash provisional recommendation: "+d+".")
        require(item["kind"]==("workset" if model==FLASH else "impression")
                and item["excerpt"] in {example(direction) for direction in ("east","west")},
                "trial_fixture_only")
    return dict(current_display="READY",workspace=workspaces)


class Wire:
    def __init__(self,key_file):
        path=Path(key_file)
        require(path.is_file() and not path.is_symlink() and path.stat().st_size<16384,"key_file")
        os.chmod(path,0o600)
        keyset=set(re.findall(r"(?<![A-Za-z0-9_-])sk-[A-Za-z0-9_-]{16,128}(?![A-Za-z0-9_-])",
                              path.read_text(encoding="utf-8-sig")))
        require(len(keyset)==1,"key_shape")
        self.__key=keyset.pop()
        path.unlink()
        self.calls=0
        self.deadline=time.monotonic()+175

    def __call__(self,model,workspaces):
        require(model in (FLASH,PRO) and self.calls<MAX_CALLS and time.monotonic()<self.deadline,
                "trial_limit")
        prompt=trial_input(model,workspaces)
        obj=dict(model=model,stream=False,thinking={"type":"disabled"},temperature=0,max_tokens=160,
                 response_format={"type":"json_object"},messages=[
                     dict(role="system",content=TASK),dict(role="user",content=canonical(prompt))])
        req=urllib.request.Request(URL,data=canonical(obj).encode(),method="POST",headers={
            "Content-Type":"application/json","Authorization":"Bearer "+self.__key})
        client=urllib.request.build_opener(NoRedirect(),
                            urllib.request.HTTPSHandler(context=ssl.create_default_context()))
        start=time.monotonic()
        self.calls+=1
        try:
            with client.open(req,timeout=30) as r:
                raw=r.read(65_537)
            require(len(raw)<=65_536,"response_size")
            response=json.loads(raw)
            item=response["choices"][0]
            require(response["model"]==model and item["finish_reason"]=="stop","response_origin")
            vote=parse_vote(item["message"]["content"])
            usage={k:response["usage"].get(k,0) for k in
                   ("prompt_tokens","completion_tokens","prompt_cache_hit_tokens","prompt_cache_miss_tokens")}
            require(all(type(v) is int and v>=0 for v in usage.values()),"usage_shape")
            return dict(vote=vote,usage=usage,elapsed=round(time.monotonic()-start,2),
                        model=model,wire_hash=hashed(obj),response_hash=hashed(vote))
        except urllib.error.HTTPError as exc:
            raise Rejected("trial_http_"+str(exc.code)) from None
        except (OSError,http.client.HTTPException,ValueError,KeyError,IndexError,TypeError):
            raise Rejected("trial_transport_or_schema") from None


def projection(packet,request,kind,ref,*,masked=False):
    """Forward only a selected typed card seed. Leave linked original text local."""
    require(packet.manifest["domains"]==["synthetic"] and
            request["messages"][0]["content"]==TASK,"trial_projection_scope")
    view=json.loads(request["messages"][-1]["content"].split("\n",1)[1])
    selected=[c["body"]["seed"] for c in view.get("image_workspace",[])
              if c["kind"]=="recall" and c["body"]["seed"]["kind"]==kind
              and c["body"]["seed"]["ref"]==ref]
    shown={ref for row in packet.manifest["included"] if row["kind"]=="image_workspace"
           for ref in row["refs"]}
    require(all(v["ref"] in shown and not v["truncated"] for v in selected),"relay_not_shown")
    require(len(selected)<=1,"relay_duplicate")
    return [] if masked else [dict(ref=v["ref"],kind=v["kind"],excerpt=v["excerpt"])
                              for v in selected]


def keep_peer(j,thread,source,record):
    """Retain the validated peer vote as a tentative report, never a native fact."""
    vote=record["vote"]
    require(record["model"]==FLASH and vote["route"] in ("east","west")
            and vote["citation"]==source and record["response_hash"]==hashed(vote),"relay_vote")
    digest(record["wire_hash"])
    threads=Threads(j)
    t,_=threads.get(thread)
    proof=j.emit("workspace.consumed",[],[source],dict(stage="shadow_provider_reply",
                 model=FLASH,wire_hash=record["wire_hash"],response_hash=record["response_hash"],
                 usage=record["usage"]))
    claim=dict(cue=PEER_CUE,statement="Flash provisional recommendation: "+vote["route"]+".",
               assessment="tentative",supports=[source],challenges=[])
    return threads.revise(thread,t.version,dict(impression=claim),refs=[proof],
                          impression_refs=[source])
