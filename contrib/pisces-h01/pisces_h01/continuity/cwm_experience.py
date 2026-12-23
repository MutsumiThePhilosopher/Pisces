"""Signed owner-local adoption of private, explicitly cited H01 file evidence.

The live Host proves current authority. Replay checks the earlier signed citation
and the exact native measurement, without a live grant, file probe, or job.
A continuity step is never passed to Store.ref as a native causal parent.
"""
import hmac
import json

from .. import events, experience
from ..codec import Rejected, fields, require, uid
from . import journal

SCHEMA = "experience.adopted/paired/1"


def _citation(store, proof):
    """Verify just the original signed artifact, never resurrect a permission."""
    c = store.control
    fields(proof, ("grant", "epoch", "thread", "artifact", "cited"))
    ref = uid(proof["artifact"])
    require(c.cfg["identity_scope"] == "single_user" and c.identity.name == "pisces"
            and store.db.execute("SELECT 1 FROM steps WHERE id=? AND visible AND kind=? AND branch=?",
                                 (ref, journal.KIND, c.root)).fetchone(), "cwm_artifact")
    row = store.adapter.original(store.db, ref)
    b = fields(row["body"], journal.BODY)
    require(row["source"] == journal.SOURCE and row["step_id"] == b["event"] == ref
            and hmac.compare_digest(journal.digest(row["seal"]), journal.seal(c, b))
            and b["schema"] == journal.SCHEMA and b["kind"] == "workset.committed"
            and b["identity"] == b["branch"] == c.root and b["mode"] == "actual"
            and (b["grant"], b["epoch"]) == (proof["grant"], proof["epoch"])
            and "private" in b["domains"] and "synthetic" not in b["domains"], "cwm_work_proof")
    body = journal.attachment(c, b["attachment"])
    work = [x["data"] for x in body["changes"] if x["collection"] == "workset"
            and x["id"] == proof["thread"]]
    cited = uid(proof["cited"])
    require(len(work) == 1 and cited in journal.parents(b, body)
            and any(a["id"] == ref and cited in a["evidence"] for a in work[0]["artifacts"]),
            "cwm_work_evidence")
    return cited


def _payload(store, proof, source, measurement):
    cited = _citation(store, proof)
    if measurement:
        item = experience._measurement(store, source, cited_prediction=cited)
        refs = item["source_refs"]
    else:
        item = experience._observation(store, source)
        # A derived sample belongs only to the cited registration that
        # actually caused it. An independent sample must itself be cited.
        parents = json.loads(store.db.execute("SELECT refs FROM events WHERE id=?", (source,)).fetchone()[0])
        require((cited == source and parents == [store.control.root]) or
                (parents == [cited] and store.db.execute(
                    "SELECT 1 FROM predictions WHERE id=? AND branch=? AND matcher='file/v1'",
                    (cited, store.control.root)).fetchone()), "cwm_observation_parent")
        refs = [source]
    return dict(schema=SCHEMA, citation=proof, item=item), refs


def reduce_adoption(store, b, seq):
    p = b["payload"]
    root = store.control.root
    source = p["item"]["source_ref"]
    measurement = p["item"]["source_class"] == "reported_prediction_measurement"
    require(b["producer"] == "operator" and b["mode"] == "actual" and b["branch_id"] == root
            and b["event_id"] == events.event_id(root, "experience.adopted", source)
            and (p, b["causal_refs"]) == _payload(store, p["citation"], source, measurement),
            "cwm_adoption_binding")
    index = experience._index_measurement if measurement else experience._index_observation
    index(store.db, b["event_id"], p["item"], seq)


def prepare(r, owner, basis, cited, source, *, measurement):
    """Read-only preparation. Missing or unsupported evidence is local."""
    j = owner.g.j
    require(r.control is j.control and cited in basis.refs and owner.basis(basis.thread) == basis,
            "cwm_stale_work")
    eid = events.event_id(j.control.root, "experience.adopted", source)
    if r.db.execute("SELECT 1 FROM episodes WHERE id=?", (eid,)).fetchone():
        return None
    w = j.get("workset", basis.thread)
    artifact = next((a["id"] for a in reversed(w.data["artifacts"]) if cited in a["evidence"]), None)
    proof = dict(grant=j.grant, epoch=j.epoch, thread=basis.thread, artifact=artifact, cited=cited)
    p, refs = _payload(r.store, proof, source, measurement)
    return eid, p, refs


def adopt(r, owner, basis, entries):
    """Local decline ends before the first write. Never mask a failed append."""
    added = 0
    for cited, sample, resolution in entries:
        for source in (sample, resolution):
            if not source or added >= 4 or (r.allowance is not None and r.allowance < 4):
                continue
            try:
                proposal = prepare(r, owner, basis, cited, source, measurement=source == resolution)
                if not proposal:
                    continue
                eid, payload, refs = proposal
                require(owner.basis(basis.thread) == basis, "cwm_stale_work")
            except Rejected:
                owner.g.controls.check_projection()
                continue
            r.record("experience.adopted", "operator", payload, refs, eid=eid)
            added += 1
    return added
