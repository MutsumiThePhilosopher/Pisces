from archive_recall import read_current_seeds
from test_native_sources import AsyncCase, Threads


class ArchiveRecall(AsyncCase):
    def test_bounded_native_pages_recover_old_current_but_not_revised_evidence(self):
        from pisces_h01.codec import hashed
        from pisces_h01.config import Control
        from pisces_h01.continuity.recall import SCAN_LIMIT
        from sandbox.native import Native

        archive = Native(self.home / "isolated-archive", personal=True)
        self.addCleanup(archive.stop)
        self.control = Control.create(self.home / "archive-control", archive.id, archive.root,
                                      {"h01_enabled": True})
        binding = hashed("synthetic archive reader")

        async def run(j, tid, gate, provider):
            threads = Threads(j)
            target = threads.open("Earlier lab", delta={"note": "pale atlas navigation record"})
            target_ref = threads.get(target)[1].ref
            invalid = threads.open("Another lab", delta={"note": "pale atlas incorrect direction"})
            threads.revise(invalid, 1, {"note": "Record withdrawn after recalibration."})
            for i in range(SCAN_LIMIT):
                threads.open(f"Recent area {i}", delta={"note": f"Transit diary with detail {i}."})
            one = read_current_seeds(j, gate.grant, provider.profile, binding, "pale atlas", pages=1)
            self.assertFalse(one.exhausted)
            self.assertEqual(one.proposals, ())
            two = read_current_seeds(j, gate.grant, provider.profile, binding, "pale atlas", pages=2)
            self.assertTrue(two.exhausted)
            self.assertEqual(two.pages, 2)
            self.assertEqual([p["ref"] for p in two.proposals], [target_ref])
            self.assertEqual(two.proposals[0]["thread"], target)
            self.assertEqual(provider.calls, [])
        self.drive(run, paired_dm=True)

    def test_fragment_is_not_a_candidate_until_same_source_is_complete(self):
        from pisces_h01.codec import hashed
        from pisces_h01.config import Control
        from sandbox.native import Native

        archive = Native(self.home / "fragment-archive", personal=True)
        self.addCleanup(archive.stop)
        self.control = Control.create(self.home / "fragment-control", archive.id, archive.root,
                                      {"h01_enabled": True})
        binding = hashed("synthetic archive reader")

        async def run(j, tid, gate, provider):
            threads = Threads(j)
            note = "cavitation " + "水泵检测" * 100
            source = threads.open("Long lab note", delta={"note": note})
            source_ref = threads.get(source)[1].ref

            def scan(pages):
                return read_current_seeds(
                    j, gate.grant, provider.profile, binding, "cavitation",
                    pages=pages, page_bytes=1024,
                )

            partial = scan(1)
            self.assertEqual(partial.proposals, ())
            self.assertEqual(partial.partial_records, 1)
            full = scan(4)
            self.assertEqual(full.partial_records, 0)
            self.assertEqual([r["ref"] for r in full.proposals], [source_ref])
            self.assertEqual(full.proposals[0]["text"], note)
            threads.revise(source, 1, {"note": "Withdrawn. Inspection scheduled."})
            self.assertEqual(scan(4).proposals, ())
        self.drive(run, paired_dm=True)
