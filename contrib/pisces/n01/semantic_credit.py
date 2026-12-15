"""Delayed evidence for a single semantic read.

Store the alternatives before the next measurement, including when a command
is never sent. Only the normal journal's matched observations close a read.
A marginal is a property of this particular prediction with the same query
and model. It cannot establish the utility of an action or a claim's truth.
"""
import torch

from .conjecture import digest


VERSION = "paired-read/1"


@torch.no_grad()
def precommit(head,book,features,current,operation,selected):
    """Use exactly the permission and time mask of the ordinary prediction.

    For each retrieved return, remove the whole group of identical measured
    semantic outcomes, also where the outcome was reused as a predecessor.
    Keep the present observation, query state and all parameters fixed.
    """
    delta,allowed = features[0][:1],features[1][:1]
    permitted = allowed[0].nonzero().flatten().tolist()
    peers = [i for i in permitted if bool(book.links[i].operation)==bool(operation)]
    vectors = dict(current=current.clone())
    if peers:
        vectors["recent16"] = book.after[peers[-16:]].mean(0)
    probes = []
    for i in selected:
        if i not in permitted:
            raise ValueError("unavailable semantic source")
        origin = book.after[i]
        related = (book.after==origin).all(1) | (book.before==origin).all(1)
        ids = (allowed[0] & related).nonzero().flatten().tolist()
        withheld = [book.links[j].after for j in ids]
        key = "without_"+str(len(probes))
        probes.append(dict(source=book.links[i].after,group=digest(withheld),excluded=len(ids)))
        vectors[key] = head((delta,allowed & ~related[None]),current[None],book).value[0]
    info = dict(version=VERSION,probes=probes,recency=[book.links[i].after for i in peers[-16:]])
    return vectors,info


def validate(packet,record):
    spec = record.get("comparators")
    if spec is None:
        if set(packet)!={"key","predicted"}:
            raise ValueError("unexpected comparison vector")
        return
    matches = record["consequences"]["matches"]
    probes = spec["probes"]
    recent = spec["recency"]
    expected = {"key","predicted","current"} | {"without_"+str(i) for i in range(len(probes))}
    if recent:
        expected.add("recent16")
    if (spec["version"]!=VERSION or len(set(recent))!=len(recent) or len(recent)>16
            or len(probes)>2 or [p["source"] for p in probes]!=[m["after"] for m in matches]
            or len({p["source"] for p in probes})!=len(probes)
            or any(not 0<p["excluded"]<=record["consequences"]["available"]
                   or len(p["group"])!=64 for p in probes)
            or any(m["available"]>=record["at"] for m in matches)
            or set(packet)!=expected
            or any(v.shape!=(2560,) or not v.isfinite().all() for k,v in packet.items() if k!="key")):
        raise ValueError("inconsistent comparison evidence")


@torch.no_grad()
def settle(packet,record,actual,variance):
    """A positive difference means a smaller error with that memory group."""
    spec = record.get("comparators")
    if spec is None:
        return None
    validate(packet,record)
    if actual.shape!=(2560,) or not actual.isfinite().all() or not 0<float(variance)<float("inf"):
        raise ValueError("bad measurement for semantic comparison")
    def loss(k):
        return float((packet[k]-actual.float()).square().sum()/variance)
    learned = loss("predicted")
    row = dict(version=VERSION,current=loss("current"),learned=learned,probes=[])
    if spec["recency"]:
        row["recent16"] = loss("recent16")
    for i,p in enumerate(spec["probes"]):
        without = loss("without_"+str(i))
        row["probes"].append(dict(**p,without=without,improvement=without-learned))
    return row
