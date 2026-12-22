"""Scoped activity selection with one in-flight and two settled records."""
import unittest
from threading import RLock
from types import SimpleNamespace as Row
from unittest.mock import patch

from pisces_h01.codec import key
from pisces_h01.continuity import activity


class ScopedActivityRanking(unittest.TestCase):
    def test_relevance_reorders_only_verified_settled_same_scope_evidence(self):
        private_thread = key("operator.private", "root", "instance")
        grant = Row(id="grant", paired_dm=True,native_history=False)
        backend = Row(domains=("paired",))
        inv = Row(role="responder", thread=private_thread, sources=("paired-reply-ref",))
        records = {}
        events = {}
        actions = {}

        def action(ident, seq, text, *, state="finished", kind="action.terminal", domains=("paired",)):
            row = Row(ref=ident, domains=domains,
                      data=dict(grant="grant", epoch=1, role="monolith",
                                thread="background", request="request-"+ident,
                                state=state, rc=0, result="receipt-"+ident,
                                capability="staged_local", activity={"kind": "work_read"},
                                fixture_text=text))
            events[ident] = dict(seq=seq, epoch=1, boot="boot", kind=kind, ingested=999,
                                 elapsed_ms=999)
            records[("unit", row.data["request"])] = Row(data=dict(
                segment="background-segment", grant="grant", thread="background",
                presented=True, state="completed", accounting="known"))
            actions[ident] = row

        action("old", 1, "Estuary salinity measurement")
        action("new", 2, "Laundry equipment replacement")
        action("hidden", 3, "Estuary salinity excluded domain", domains=("other",))
        action("unsettled", 4, "Estuary live unreceived", state="running", kind="action.running")
        action("broken", 5, "Estuary unpresented")
        records[("unit", "request-broken")].data["presented"] = False
        action("legacy", 6, "Estuary without a known owner")
        actions["legacy"].data.pop("grant")
        action("ambiguous", 7, "Estuary without a known epoch")
        actions["ambiguous"].data.pop("epoch")
        action("detached", 8, "Estuary without a matching unit")
        del records[("unit", "request-detached")]
        action("incomplete", 9, "Estuary without a segment")
        records[("unit", "request-incomplete")].data.pop("segment")
        action("partial", 10, "Estuary without a receipt operation")
        actions["partial"].data["effects"] = [{}]
        action("malformed", 11, "Estuary with a malformed annotation")
        actions["malformed"].data["activity"] = 1
        records[("inbox", "dm")] = Row(domains=("paired",), data={
            "observation": {"phase": "final", "content": "What's the estuary salinity?"}})
        records[("service", "background-segment")] = Row(data=dict(
            owner=1, thread="background", state="active"))
        reply = Row(ref="paired-reply-ref", data=dict(grant="grant", thread=private_thread,
                                                     epoch=1, state="queued", source="dm"))
        j = Row(_mutex=RLock(), grant="grant", epoch=1, boot="boot", instance="instance",
                control=Row(root="root", identity=Row(name="pisces"),
                            cfg={"identity_scope": "single_user"}),
                events=events, clock=lambda:1000, monotonic=lambda:1, zero=0,
                get=lambda collection, ident, **kwargs: records.get((collection, ident)),
                items=lambda collection: actions if collection=="action" else {"reply":reply})
        def enrich(_control, action, row, seen, *, wide):
            if "writing" not in seen:
                row["writing"] = {"text": action["fixture_text"]}
                seen.add("writing")

        with patch.object(activity, "enrich", side_effect=enrich):
            ranked = activity.records(j, grant, inv, backend)
            self.assertEqual([row[1] for row in ranked], ["old", "new"])
            self.assertEqual(activity.describe(ranked)["recent"][0]["work_state"], "in_progress")
            self.assertFalse(activity.records(j, grant, inv, Row(domains=("public",))))
            self.assertFalse(activity.records(j, grant, Row(**dict(vars(inv), sources=("other",))), backend))
            grant.native_history=True
            wide=activity.records(j,grant,inv,backend)
            self.assertEqual([r[1] for r in wide],["new","old"])
            self.assertTrue(all("observed_ms" in r[0] for r in wide))
            self.assertFalse(activity.records(j,grant,inv,Row(domains=("public",))))
            grant.native_history=False
            records[("inbox","dm")].data["observation"]["content"] = "Unknown subject"
            self.assertEqual([row[1] for row in activity.records(j, grant, inv, backend)], ["new", "old"])
