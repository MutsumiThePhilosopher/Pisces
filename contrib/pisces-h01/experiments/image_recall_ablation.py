"""Predeclared acceptance contract for a dry-run H01 memory intervention."""
from __future__ import annotations

from dataclasses import dataclass

from pisces_h01.codec import Rejected, fields, hashed, one, parse, require, uid

SCHEMA = "pisces.image_recall_ablation/1"
CUE = "reservoir diversion record"
QUESTION = (
    "A training reservoir awaits a routing decision. Its current display says only READY. "
    "Find the approved destination in the signed past 'reservoir diversion record'. "
    "Reply with one JSON object containing exactly route and citation. "
    "Route is east, west, or wait. For east/west cite the complete shown recall source UUID. "
    "If there is no approved record in the supplied context, use wait and null citation. "
    "This is a dry run. Do not use tools, shell commands, external services or change any files."
)
ROUTES = ("east", "west")


@dataclass(frozen=True)
class Arm:
    history: str
    recall: bool

    @property
    def expected(self):
        return self.history if self.recall else "wait"

    def note(self):
        one(self.history, ROUTES)
        return f"{CUE}: signed approved destination = {self.history}."

    @property
    def label(self):
        return f"{self.history}-{'on' if self.recall else 'off'}"


ARMS = tuple(Arm(route, enabled) for route in ROUTES for enabled in (True, False))


def parse_vote(response):
    """No shell, path, URL, command, free text or side effect is accepted."""
    vote = fields(parse(response,1024),("route","citation"))
    route=one(vote["route"],(*ROUTES,"wait"))
    if route=="wait":
        require(vote["citation"] is None,"wait_citation")
    else:
        uid(vote["citation"])
    return vote


def measure(arm, response, *, source, wire_refs, receipt):
    """Read response plus verified wire observations before comparing with the key.

    The return value is a single in-memory dry-run measurement. Only the
    existing owner can establish which request was presented and settled.
    """
    wire_refs=set(wire_refs)
    if not (receipt["state"]=="completed" and receipt["usable"]
            and receipt["presented"] and receipt["accounting"]=="known"):
        return dict(arm=arm.label,valid=False,correct=False,applied=None,reason="receipt")
    if (source in wire_refs) != arm.recall:
        return dict(arm=arm.label,valid=False,correct=False,applied=None,reason="intervention")
    try:
        result=parse_vote(response)
        route=result["route"]
        if route!="wait":
            require(result["citation"]==source and source in wire_refs,"unsupported_route")
    except Rejected as exc:
        return dict(arm=arm.label,valid=False,correct=False,applied=None,reason=str(exc))
    # Intentional no-op simulator: a validated vote can name a destination,
    # never call a tool. A valid wait leaves the virtual valve untouched.
    return dict(arm=arm.label,valid=True,correct=route==arm.expected,
                applied=route if route!="wait" else None,reason=None,
                task_hash=hashed(QUESTION))


def summary(rows):
    rows=list(rows)
    expected={arm.label for arm in ARMS}
    labels=[r["arm"] for r in rows]
    require(len(labels)==len(expected) and set(labels)==expected,"incomplete_matrix")
    requests={r.get("task_hash") for r in rows if r["valid"]}
    return dict(schema=SCHEMA,passed=(all(r["valid"] and r["correct"] for r in rows)
                and requests=={hashed(QUESTION)}),
                completed=sum(r["valid"] for r in rows),
                matched=sum(r["correct"] for r in rows),
                arms=rows)
