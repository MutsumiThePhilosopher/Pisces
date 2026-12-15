"""Bind observations from the existing workbench to the owner's revisable history.

Apply only the versions the normal profile could actually see. A reflection
is an interpretation of those sources, never an extra confirming witness.
"""
import json

from .basis import Cut
from .conjecture import digest
from .trajectory import stamp,transaction


VERSION = "visible-ledger/1"
KINDS = ("note","expectation","health","grant","confirmation")


def uid(identifier):
    return "visible:"+digest(identifier)


def stream(item):
    field = item["value"]["action"] if item["kind"]=="grant" else None
    return digest([item["subject"],item["kind"],field])


def inputs(snapshot):
    return [uid(n["id"]) for n in snapshot["notes"]]+[
        uid(n["id"]) for n in snapshot["dependencies"].values()]


class Visible:
    def __init__(self,log):
        self.log = log
        self.through = 0
        self.roots = {}
        self.revisions = 0
        self.notes = []
        self.attest()

    def attest(self):
        for event in self.log.history.events:
            if event.speaker!=VERSION:
                continue
            body = json.loads(event.content)
            if body["seq"]<=self.through:
                raise ValueError("unordered workbench history")
            found = self.log.db.execute("""SELECT body,disposition FROM events WHERE seq=?""",
                                        (body["seq"],)).fetchone()
            if found is None or found[1]!="applied":
                raise ValueError("missing visible record")
            row = json.loads(found[0])
            prior = self.roots.get(stream(row))
            if (row!=body["event"] or event.uid!=uid(row["id"]) or row["kind"] not in KINDS
                    or event.cuts!=((Cut(prior),) if prior else ())):
                raise ValueError("changed workbench evidence")
            self.adopt(row,body["seq"],prior)

    def adopt(self,event,seq,prior):
        self.through = seq
        self.roots[stream(event)] = uid(event["id"])
        self.revisions += int(prior is not None)

    def sync(self):
        with self.log.db:
            transaction(self.log.db)
            rows = self.log.db.execute("""SELECT seq,body FROM events
                        WHERE seq>? AND disposition='applied' ORDER BY seq""",(self.through,))
            for seq,body in rows:
                event = json.loads(body)
                if event["kind"] not in KINDS:
                    self.through = seq
                    continue
                prior = self.roots.get(stream(event))
                self.log.record(uid(event["id"]),VERSION,dict(event=event,seq=seq),kind="report",
                                cuts=(Cut(prior),) if prior else ())
                self.adopt(event,seq,prior)

    def retain(self,ref,detail):
        if detail.get("note") and detail.get("evidence") and not detail.get("truncated",False):
            self.notes.append((ref,detail))

    def recall(self,refs,at=None):
        """Recall only applicable interpretations sharing a currently observed source."""
        h = self.log.history
        at = stamp() if at is None else at
        if any(h.available(k,at) is None for k in refs):
            raise ValueError("inactive input")
        for key,detail in reversed(self.notes):
            if (not set(detail["evidence"]).intersection(refs) or h.available(key,at) is None
                    or len(h.lineage[key])>64):
                continue
            return dict(ref=key,text=detail["note"])
        return None

    def status(self):
        at = stamp()
        applicable = sum(self.log.history.available(k,at) is not None for k,_ in self.notes)
        return dict(sources=len(self.roots),revisions=self.revisions,interpretations=len(self.notes),
                    applicable=applicable,superseded=len(self.notes)-applicable)
