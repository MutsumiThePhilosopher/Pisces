"""Owner binding shared by the observation, review and history adapters.

A private source is usable only inside the existing paired event-inbox host.
The caller never supplies an account, permission, path, or a list of raw ids.
"""
from contextlib import contextmanager
from dataclasses import dataclass
from types import SimpleNamespace

from ..adapter import Adapter
from ..codec import Rejected, key, require
from ..store import References
from .journal import digest
from .threads import Threads

OBSERVER = "h01.cwm.observation"
REPORT = "h01.cwm.report"


@contextmanager
def reading(j):
    """No schema updates, projection writes or recursive locks during a read."""
    from ..runtime import reading as snapshot
    with snapshot(j.control) as db:
        yield SimpleNamespace(db=db, control=j.control, store=References(Adapter(j.control), db))


@dataclass(frozen=True)
class Basis:
    thread: str
    work: str
    refs: tuple
    domains: tuple


def checked(g, thread):
    """Keep OWL's isolated path separate from the live owner."""
    j = g.j
    require(j._owner and j._owner == (j.instance, j.grant, j.epoch)
            and j.grant == g.grant.id and j._domain == g.grant.purpose, "cwm_owner")
    if j._domain == "synthetic":
        return None
    owner = getattr(g, "cwm", None)
    require(type(owner) is Owner and owner.g is g, "cwm_owner_scope")
    return owner.basis(thread)


def segment(thread, subject):
    return key("cwm.source", thread, subject)


def current_epoch(j, record):
    event = j.events.get(record.ref)
    return bool(event and (event["grant"], event["epoch"]) == (j.grant, j.epoch))


def _current_sources(g, thread, versions):
    """An updated local receipt may refresh this thread's next read.

    Preserve every pending-write and unrelated-source fence. Never change
    the workset versions or an existing request's exact execution readset.
    """
    j = g.j
    for resource, version in g.inbox.deps.snapshot(versions).items():
        if versions[resource] == version:
            continue
        if version < versions[resource] or not resource.startswith("cwm."):
            return False
        stream = resource.removeprefix("cwm.")
        revision = j.get("dependency", resource)
        for source in (OBSERVER, REPORT):
            head = j.get("stream", key("segment", source, stream))
            if not head or not revision or head.ref != revision.ref:
                continue
            row = j.get("inbox", head.data["id"])
            if row and row.ref == head.ref and current_epoch(j, row):
                obs = row.data["observation"]
                if (obs["source"] == source and obs["segment"] == stream and obs["domain"] == "private"
                        and obs["threads"] == [thread] and obs["effects"] == [resource]
                        and obs["phase"] in ("final", "edited")):
                    break
        else:
            return False
    return True


def check_worker_citations(job, refs, *, finished=False):
    """Only this worker's own, already acknowledged file registrations.

    The signed action receipt is checked before consulting any supplied ID.
    Operator reports and independent samples remain host-only inputs.
    """
    from .. import events, experience
    owner = getattr(job.g, "cwm", None)
    require(refs and type(owner) is Owner and owner.g is job.g, "workset_proposal")
    owner.check()
    j, u = job.j, job.u
    record = j.get("action", job.id, required=True)
    action = record.data
    require(j is owner.g.j and current_epoch(j, record)
            and action["thread"] == u["thread"] and action["run"] == job.run
            and action["request"] == u["request"] and u["role"] == "monolith"
            and action["attempts"] == 1 and not action.get("pending") and not action.get("partial")
            and (action["state"] == "finished" and action["rc"] == 0 if finished
                 else action["state"] == "running"), "workset_proposal")
    acknowledged = {e["receipt"] for e in action["effects"] if e["operation"] == "append"}
    require(set(refs) <= acknowledged, "workset_proposal")
    with reading(j) as r:
        for ref in refs:
            _, reg = experience._verified_native(r.store, ref, "prediction.registered", "model")
            causes = reg["causal_refs"]
            require(len(causes) == 3 and causes[1:] == [job.run, j.control.root]
                    and ref == events.event_id(j.control.root, "receipt", causes[0])
                    and r.db.execute("""SELECT 1 FROM predictions p JOIN requests q ON q.receipt=p.id
                            WHERE p.id=? AND p.branch=? AND p.matcher='file/v1'
                            AND p.basis='[]' AND p.conditions='[]' AND q.id=? AND q.status='accepted'""",
                            (ref, j.control.root, causes[0])).fetchone(), "workset_proposal")


class Owner:
    """One instance per authenticated Host, no evolving state or new store."""
    def __init__(self, gate):
        self.g = gate
        self.holder = gate.j._owner
        self.pair = gate.compiler.pair_digest
        self.fence = gate.controls.fence("monolith")

    def check(self):
        g = self.g
        j = g.j
        require(g.cwm is self and g.controls.grant is g.grant and g.grant.research_inbox
                and g.grant.purpose == j._domain == "private" and g.grant.mode == "active"
                and self.holder == j._owner == (j.instance, g.grant.id, j.epoch)
                and j.grant == g.grant.id and j.control.cfg["identity_scope"] == "single_user"
                and j.control.identity.name == "pisces" and not g.draining and not g.closing
                and self.pair and digest(self.pair) == g.compiler.pair_digest
                and g._paired_image_transport(), "cwm_paired_owner")
        g.controls.check("monolith", self.fence)

    def basis(self, thread):
        self.check()
        g, j = self.g, self.g.j
        t, w = Threads(j).get(thread)
        domains = tuple(sorted(set(t.domains + w.domains)))
        require(t.data["state"] != "archived" and "private" in domains
                and not j.get("followup", thread) and not j.get("migration", thread)
                and _current_sources(g, thread, w.data["versions"]), "cwm_workset")
        for profile in g.grant.profiles:
            profile.allows(domains, "monolith")
        # Same citation order and bound as dynamics_prediction.read_samples.
        # A handover does not silently import a previous grant's citations.
        refs = {}
        for item in reversed(w.data["artifacts"]):
            event = j.events.get(item["id"])
            if (not event or event["kind"] != "workset.committed"
                    or (event["grant"], event["epoch"]) != (j.grant, j.epoch)):
                continue
            for ref in item["evidence"]:
                refs[ref] = None
                if len(refs) == 32:
                    return Basis(thread, w.ref, tuple(refs), domains)
        return Basis(thread, w.ref, tuple(refs), domains)

    def active(self):
        j = self.g.j
        row = j.get("runtime", j.grant)
        thread = row and row.data.get("subject")
        if thread and row.data.get("epoch") == j.epoch:
            try:
                basis = self.basis(thread)
                if basis.refs:
                    return basis
            except Rejected:
                self.g.controls.check_projection()
        return None

    def visible(self, record):
        """Old grants and unrelated work never feed the live announcement queue."""
        obs = record.data["observation"]
        if (not current_epoch(self.g.j, record) or obs["domain"] != "private"
                or len(obs["threads"]) != 1):
            return False
        try:
            return bool(self.basis(obs["threads"][0]).refs)
        except Rejected:
            return False

    def bind(self, compiler, inv, binding):
        from .cwm_context import Bound
        if compiler is self.g.compiler and inv.role == "monolith" and not binding.get("read_test"):
            return Bound(self, inv, binding)

    def history(self, envelope):
        """Condense only returned rows. No lookup, inferred outcome or new citation."""
        self.check()
        require(envelope["grant"] == self.g.j.grant and envelope["role"] == "monolith",
                "cwm_history_owner")
        packet = envelope["packet"]
        if packet["items"]:
            return dict(kind=packet["kind"], references=packet["source_refs"],
                        goal_outcome=packet["goal_outcome"], skill=packet["skill"],
                        meaning=envelope["meaning"])
