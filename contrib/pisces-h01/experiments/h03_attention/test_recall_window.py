from unittest.mock import patch

from recall_window import useful_worksets
from test_native_sources import AsyncCase, Threads


class RecallWindow(AsyncCase):
    def test_blank_worksets_displace_old_evidence_before_lexical_ranking(self):
        from pisces_h01.continuity import cognition_loop

        async def run(j, tid, gate, _):
            threads = Threads(j)
            old = threads.open("Older material", delta={"note": "cobalt inlet calibration"})
            old_ref = threads.get(old)[1].ref
            for i in range(96):
                threads.open(f"Empty notebook {i}")
            loop = cognition_loop.CognitiveLoop(gate)
            self.assertEqual(loop._memory({"synthetic"}, "cobalt inlet"), [])
            shortlist = useful_worksets(j, {"synthetic"})
            self.assertEqual([row.ref for row in shortlist], [old_ref])
            self.assertEqual(useful_worksets(j, set()), [])
            # Swap the shortlist only; run the real encoder boundary and ranker.
            with patch.object(cognition_loop, "nlargest", return_value=shortlist):
                hits = loop._memory({"synthetic"}, "cobalt inlet")
            self.assertEqual([hit["seed"]["ref"] for hit in hits], [old_ref])
            self.assertTrue(all(hit["match"] == ["exact"] for hit in hits))
        self.drive(run)

    def test_native_memory_default_is_lexical_and_local_encoder_is_optional(self):
        from pisces_h01.continuity import cognition_loop

        async def run(j, tid, gate, _):
            threads = Threads(j)
            record = threads.open("Old journey", delta={"note": "The ferry berth is closed."})
            expected = threads.get(record)[1].ref
            loop = cognition_loop.CognitiveLoop(gate)
            self.assertIsNone(loop.memory_encoder)
            self.assertEqual(loop._memory({"synthetic"}, "何处不能靠船"), [])
            trace = []

            def fixture_encoder(text):
                trace.extend(text)
                return [(1, 0)] * len(text)

            loop.memory_encoder = fixture_encoder
            hits = loop._memory({"synthetic"}, "何处不能靠船")
            self.assertEqual(trace, ["何处不能靠船", "the ferry berth is closed."])
            self.assertEqual([hit["seed"]["ref"] for hit in hits], [expected])
            self.assertEqual(hits[0]["match"], ["dense"])
            self.assertEqual(loop._memory(set(), "何处不能靠船"), [])
        self.drive(run)
