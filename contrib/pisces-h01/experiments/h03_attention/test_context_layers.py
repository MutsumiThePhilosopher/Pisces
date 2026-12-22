from dataclasses import replace

from test_native_sources import AsyncCase, message, replay, snapshot
from nominations import EvidenceHead, Nominations, Proposal
from pisces_h01.continuity.threads import Threads
from context_layers import render
from framing import pack


class ContextLayers(AsyncCase):
    def test_native_focus_and_workset_survive_contention_but_not_revocation(self):
        async def run(j, tid, g, terra):
            other = Threads(j).open("second focal thread")
            pin = replace(message(tid, 1, "stable work"), threads=(tid, other))
            local = message(tid, 2, "only in the first thread")
            noisy = replace(message(tid, 3, "unrelated new event"), threads=(tid, other))
            remote = message(other, 4, "only in the second thread")
            ids = [await g.inbox.receive(item) for item in (pin, local, noisy, remote)]
            src = snapshot(j, ids)
            roots = {s.input_id: root for root, s in src.items()}
            heads = {r: EvidenceHead(s.revision, s.domains) for r, s in src.items()}
            nominations = Nominations({"a": "perception", "b": "recall"})
            for producer, i, priority in (("a", 2, 5), ("b", 3, 9)):
                nominations.update(producer, 1, [
                    Proposal(producer, ((roots[ids[i]], 1, {"seen": i}),), priority)])
            # The shared election is unchanged when each reader renders its own focus.
            board = nominations.elect(1, heads, slots=1, byte_cap=1000).decision

            def read(view, thread=tid, domains=("synthetic",), cap=1024, decision=board):
                return render(view, workset=ids[:1], focus=(ids[0], ids[1], ids[3]),
                              election=decision, input_ids=ids, reader_thread=thread,
                              authorized=domains, workset_bytes=cap, focus_bytes=1024)

            first, second = read(j), read(j, thread=other)
            self.assertEqual(first["workset"], second["workset"])
            a, b = (pack(rows, byte_cap=4096) for rows in (first, second))
            self.assertEqual(a.prefix_hash, b.prefix_hash)
            self.assertNotEqual(a.wire, b.wire)
            self.assertEqual([r["content"] for r in first["focus"]], ["only in the first thread"])
            self.assertEqual([r["content"] for r in second["focus"]], ["only in the second thread"])
            self.assertEqual(first["broadcast"], [])
            self.assertEqual(second["broadcast"][0]["cards"][0]["body"], {"seen": 3})
            off = read(j, thread=other, decision={"selected": []})
            self.assertEqual((off["workset"], off["focus"]), (second["workset"], second["focus"]))
            self.assertEqual(read(j, domains=()), {"workset": [], "focus": [], "broadcast": []})
            self.assertEqual(read(j, cap=2)["workset"], [])
            ids.append(await g.inbox.receive(replace(pin, revision=2, phase="deleted", content="gone")))
            cold = replay(self.control)
            restored = read(cold)
            self.assertEqual(restored["workset"], [])
            self.assertNotEqual(pack(restored, byte_cap=4096).prefix_hash, a.prefix_hash)
            self.assertEqual(read(cold)["focus"], first["focus"])
            self.assertEqual(read(cold, thread=other)["broadcast"], second["broadcast"])
        self.drive(run)
