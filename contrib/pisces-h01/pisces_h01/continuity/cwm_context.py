"""Request-local presentation on the existing common board.

No alternative attention pass. A read must fit and have an actual carrier in
the transmitted increment. A missing carrier never becomes negative evidence.
"""
from .. import events
from ..codec import Rejected, canonical, hashed, key, public_data, require
from .cwm_attributed_knowledge import NativeAttributedRead
from .cwm_compiler_filter import _Bound
from .cwm_read_service import NativeCWMRead
from .cwm_scope import OBSERVER, REPORT, reading
from .cwm_situation import NativeSituationRead, SituationSource
from .cwm_sources import collect
from .h04_inquiry_review import read_review
from .probe_inquiries import cited_criteria

SCHEMA = "pisces.cwm.review/1"


def _summarize(board, r, controls, inv, binding, mappings):
    observed = tuple(m for m in mappings if m.source == OBSERVER)
    reports = tuple(m for m in mappings if m.source == REPORT)
    result = {}
    if observed:
        reader = NativeSituationRead(board, r, controls, inv, binding, sources=observed)
        packet = reader.read(max_bytes=16384)
        rows = []
        for source in packet.get("sources", ()):
            for sample in source.get("observations", ()):
                # The displayed notice already contains the values. Only add
                # the distinction between dated evidence and current support.
                rows.append(dict(ref=sample["source_ref"], observed_at=sample["occurred_at"],
                                 applicability=sorted({f["applicability"] for f in sample["facts"]})))
        if rows:
            result["observations"] = rows
    if reports:
        reader = NativeAttributedRead(board, r, controls, inv, binding, sources=reports)
        packet = reader.read()
        rows = []
        for source in packet.get("sources", ()):
            for item in source.get("items", ()):
                if item["status"] == "active_attributed":
                    rows.append({k: item[k] for k in ("source_ref", "category", "attribution",
                                                      "proposition", "polarity", "truth_verified")})
        if rows:
            result["reports"] = rows
            obligations = read_review(reader, packet)["obligations"]
            if obligations:
                result["conflicts"] = [dict(issue=item["issue_key"], reason=item["reason"],
                                            refs=[x["ref"] for x in item["sources"]],
                                            truth_verified=False) for item in obligations]
    return result


def _measured(r, entries):
    """Only the current direct resolution, with its earlier operator adoption."""
    rows = []
    for pid, sample, resolution in entries:
        if not resolution:
            continue
        eid = events.event_id(r.control.root, "experience.adopted", resolution)
        if not r.db.execute("""SELECT 1 FROM episodes WHERE id=? AND source='observer_adopted'
                AND access_scope='owner_local' AND steps=?""", (eid, canonical([pid, sample, resolution]))).fetchone():
            continue
        original = events.verify(r.control, r.store.adapter.original(r.db, eid))
        item = original["payload"].get("item")
        if (original["producer"] == "operator" and item and item["registration_ref"] == pid
                and item["observation_ref"] == sample and item["source_ref"] == resolution):
            rows.append(dict(prediction=pid, measurement=sample, resolution=resolution,
                             measured_at=item["measurement_time"], status=item["prediction_status"],
                             actual=item["actual"], worker_attribution="unknown"))
            if len(rows) == 4:
                break
    return rows


class Bound(_Bound):
    """One synchronous compile. Never keep a Runtime open over an await."""
    def __init__(self, owner, inv, binding):
        self.owner = owner
        self.g = owner.g
        super().__init__(self._reader(None, inv, binding), OBSERVER)
        self.accepted = {}

    def _reader(self, r, inv, binding):
        return NativeCWMRead(self.g.compiler.workspace, r, self.g.controls, inv, binding,
                             observer_source=OBSERVER)

    def recognized(self, obs):
        return obs["source"] in (OBSERVER, REPORT)

    def current(self, rec):
        j = self.g.j
        try:
            o = rec.data["observation"]
            head = j.get("stream", key("segment", o["source"], o["segment"]))
            require(head and j.get("inbox", head.data["id"]) == rec and
                    j.events[rec.ref]["epoch"] == j.epoch, "cwm_stream")
            with reading(j) as r:
                reader = self._reader(r, self.reader.inv, self.reader.binding)
                _, _, profile = reader._context()
                profile.allows(rec.domains, "monolith")
                reader.authorize(o)
                if o["source"] == OBSERVER and o["coverage"] == "sample":
                    require(_Bound(reader, OBSERVER).current(rec), "cwm_snapshot")
                elif o["source"] == REPORT:
                    require(o["content"] == canonical(dict(kind="attributed_reports", count=len(o["refs"]),
                                                            truth_verified=False)), "cwm_report")
                else:
                    # Invalidations carry no current value.
                    from ..codec import parse
                    note = parse(o["content"], 4096)
                    require(note == dict(kind="instrumented_observation", status="snapshot_invalidated",
                                         object=note.get("object"), current_rule=None,
                                         current_applicability="unknown", authority=None), "cwm_invalidation")
            self.accepted[rec.ref] = o
            return True
        except (Rejected, ValueError, KeyError, TypeError, AttributeError):
            return False

    def review(self, data):
        g, j = self.g, self.g.j
        inv = self.reader.inv
        try:
            basis = self.owner.basis(inv.thread)
            if not basis.refs:
                return None
            shown = {d["ref"] for d in data["deltas"]}
            shown.update(ref for card in data.get("image_workspace", ())
                         for ref in card["body"].get("source_refs", ()))
            records = {k: v for k, v in self.accepted.items() if k in shown}
            sources = tuple(SituationSource(o["source"], o["segment"], o["domain"], inv.thread)
                            for o in records.values())
            with j._mutex, reading(j) as r:
                current, entries = collect(r, basis)
                result = _summarize(self.reader.board, r, g.controls, inv,
                                    self.reader.binding, sources)
                questions = cited_criteria(self.owner, basis, current.forecasts)
                if questions:
                    result["questions"] = questions[:3]
                measured = _measured(r, entries)
                if measured:
                    result["measurements"] = measured
                from .cwm_selected_stage_forecast import declared
                prospective = declared(self._reader(r, inv, self.reader.binding), current.forecasts, records)
                if prospective:
                    result["prospective"] = prospective
            if not result:
                return None
            result.update(schema=SCHEMA, workset=basis.work, authority=None, goal_outcome="unknown")
            public_data(result)
            require(len(canonical(result).encode()) <= 4096 and self.owner.basis(inv.thread) == basis,
                    "cwm_local_review")
            refs = {basis.work, *records}
            refs.update(ref for o in records.values() for ref in o["refs"])
            for row in measured:
                refs.update((row["prediction"], row["measurement"], row["resolution"]))
            refs.update(x["prediction"] for x in result.get("questions", ()))
            if prospective:
                refs.add(prospective["prediction"])
            part = dict(kind="cwm_review", thread=inv.thread, refs=sorted(refs),
                        domains=list(basis.domains), hash=hashed(result), workset=basis.work)
            if prospective:
                part["prospective"] = prospective
            return result, part
        except (Rejected, ValueError, KeyError, TypeError, AttributeError):
            return None


def validate(part, data, envelope):
    review = data["cwm_review"]
    require(review["schema"] == SCHEMA and envelope["role"] == "monolith"
            and part["thread"] == data["thread"] == envelope["thread"]
            and part["workset"] == review["workset"] and part["workset"] in part["refs"]
            and part.get("prospective") == review.get("prospective")
            and review["authority"] is None and review["goal_outcome"] == "unknown"
            and hashed(review) == part["hash"], "cwm_review_binding")
