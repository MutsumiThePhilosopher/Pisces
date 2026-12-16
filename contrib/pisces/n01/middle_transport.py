"""Opt-in numerical coprocessor for an already pinned N04 plan.

Local perception, association, evidence, admission, memory and effects stay
with the owner. Never convert a numerical read to a legacy image request
or retry a dispatched sample on another device.
"""
import json
from pathlib import Path
import time
from types import SimpleNamespace

from . import accelerator
from .conjecture import canonical,digest

PROTOCOL = "n04-plan/1"
LIMIT = 9*1024*1024
RESPONSE = 2*1024*1024


def permitted(data):
    """The same privacy boundary applies to the non-textual memory bank."""
    return not any(accelerator.SENSITIVE.search(canonical(data.get(k)))
                   for k in ("prompt","middle","answer_schema"))


def encode(data,version):
    from . import middle_service,decoding
    required = {"op","revision","read","limit","neural","middle","prompt","thinking","seed"}
    if (set(data)-{"answer_schema"}!=required or data["op"]!="plan"
            or data["middle"]["version"]!=version or data["neural"]["version"]!=version
            or not permitted(data) or not 1<=len(data["prompt"])<=15000
            or not 1<=data["thinking"]<=4096 or not 32<=data["limit"]<=1536
            or len(data["read"])>4 or any(set(x)!={"desc","value"} or
                x["desc"]["revision"]!=data["revision"] for x in data["read"])):
        raise ValueError("unbound numerical plan")
    middle_service.check(data["neural"],data["middle"])
    decoding.profile(data["seed"],True)
    if "answer_schema" in data:
        decoding.format_binding(data["answer_schema"])
    raw = canonical(data).encode()+b"\n"
    if len(raw)>LIMIT:
        raise ValueError("reduce the numerical working set")
    return raw


def verify(result,data,meta,encoder):
    from . import decoding,deliberation,middle_service,native_memory
    service = result["service"]
    value = result["value"]
    native = value["native"]
    memory = native["memory"]
    written = value["neural"]
    records = data["middle"]["records"]
    phase = native["phases"]
    fmt = decoding.format_binding(data["answer_schema"]) if "answer_schema" in data else None
    if (result["route"]!=PROTOCOL or result["request"]!=digest(data)
            or result["device"]!=service["embedding"] or service["embedding"]!="cuda:0"
            or service["parameter_devices"]!=["cuda:0"] or service["trainable"]!=0
            or service["revision"]!=data["revision"] or service["revision"]!=meta["model"]["revision"]
            or service["hashes"]!=meta["model"]["expected_sha256"]
            or service["transformers"]!=meta["model"]["transformers"]
            or service["parameters"]!=meta["model"]["model_parameters"]
            or service["dtype"]!=meta["model"]["dtype"] or service["middle"]!=digest(meta)
            or service["encoder"]!=encoder or native["tokenizer"]!=encoder or memory["encoder"]!=encoder
            or any(obj["matrix"]!=meta["matrix"] for obj in (service,native,written))
            or native["grid"]!=[x["desc"] for x in data["read"]]
            or value["imprints"]!=[x["desc"]["seal"] for x in data["read"]]
            or value["input_device"]!="cuda:0" or value["output_device"]!="cuda:0"
            or value["context"]!=digest(data["prompt"]) or value.get("answer_format")!=fmt
            or value["sampling"]!=decoding.profile(data["seed"],True)
            or not deliberation.check(value["deliberation"],data["thinking"])
            or [z["item"] for z in memory["items"]]!=[digest(z) for z in records]
            or written["bank"]!=digest(memory) or not isinstance(value["answer"],str)
            or len(value["answer"])>16000 or type(value["truncated"]) is not bool
            or native["stop"]!=("answer-limit" if value["truncated"] else "complete")):
        raise ValueError("numerical plan evidence mismatch")
    work = SimpleNamespace(uid="verification",text=data["prompt"],binding=result["request"],
                 snapshot=dict(state=None),asked=0,neural=data["neural"],middle=data["middle"])
    native_memory.segment(work,native,None,0)
    middle_service.returned(written,work.neural,value)
    a,b = phase["thinking"],phase["answer"]
    if (a["steps"]!=value["deliberation"]["generated"] or a["closed"]!=value["deliberation"]["closed"]
            or len(a["input"])!=value["deliberation"]["input"]
            or value["tokens"]!=[len(b["input"]),b["steps"]] or not 0<b["steps"]<=data["limit"]
            or b["closed"]==value["truncated"] or b["answer_start"]!=value["answer_start"]
            or not 0<=b["answer_start"]<=b["steps"]):
        raise ValueError("unverified continuation")


def exchange(path,data,halt,release,language):
    from . import middle_fit
    start = time.monotonic()
    try:
        folder,version = release[:2]
        meta = middle_fit.read(Path(folder)/"manifest.json")
        if digest(meta)!=version:
            raise ValueError("unverified model version")
        line = encode(data,version)
        raw = accelerator.transact(path,line,halt,timeout=455.,limit=RESPONSE)
        result = json.loads(raw)
        if result.get("error"):
            return dict(error="compute_unavailable",cost=None,route=PROTOCOL)
        spec = dict(meta["model"],device="cuda:0",torch=result["service"]["torch"])
        encoder = middle_fit.encoder_identity(Path(language),spec)
        verify(result,data,meta,encoder)
        result.update(transport_s=round(time.monotonic()-start,4),transfer_bytes=len(line))
        return result
    except (AttributeError,IndexError,KeyError,TypeError,RuntimeError,OverflowError) as e:
        raise ValueError("invalid N04 calculation") from e
