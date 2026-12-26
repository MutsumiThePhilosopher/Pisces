"""The personal view consumes current CWM provenance without copying a fact."""
from pisces_h01.continuity.cwm_observer_producer import SourceMapping, publish_current
from pisces_h01.continuity.personal_state import CwmChannel, PersonalState
from pisces_h01.continuity.journal import replay

from continuity_fixture import AsyncCase
from .replay import NativePanels, SUBJECT, SCOPE


class CurrentCwm(AsyncCase):
    settings = NativePanels.settings
    options = NativePanels.options

    def test_real_signed_revision_and_invalidation(self):
        owner = None

        async def run(j, thread, gate, _provider):
            nonlocal owner
            path = self.native.work / self.control.cfg["probe_dir"]
            path.mkdir()
            location = path / "access.json"
            mapping = SourceMapping("synthetic.access-measurement", "access.source", "access.json",
                                    "synthetic", thread, "access.cwm")
            which = CwmChannel("studio", "constraint", mapping)
            owner = PersonalState(gate, thread, SUBJECT, SCOPE, (which,))

            def inspect(version, rule):
                location.write_text(f'{{"version":{version},"rule":"{rule}"}}', encoding="utf-8")
                self.clock.advance(20)
                with self.open() as runtime:
                    return tuple(runtime.probe("access.json", field) for field in ("version", "rule"))

            original = inspect(1, "Afternoon access")
            first = await publish_current(gate, mapping, original)
            self.assertTrue(first["published"])
            snapshot = owner.read()
            item = snapshot.knowledge[which.label]
            self.assertEqual((item.value, item.category, item.source_refs), ("Afternoon access", "current", original))
            self.assertFalse(owner.reviews())

            new = inspect(2, "Morning access")
            # An independently recorded edit invalidates the prior snapshot
            # even if the owner has not published a new Inbox carrier yet.
            self.assertNotIn(which.label, owner.read().knowledge)
            second = await publish_current(gate, mapping, new)
            self.assertTrue(second["published"])
            snapshot = owner.read()
            changed = snapshot.knowledge[which.label]
            self.assertEqual((changed.value, changed.source_refs), ("Morning access", new))
            old, = snapshot.history[which.label]
            self.assertEqual((old.ref, old.category, old.ended_at), (item.ref, "historical", changed.observed))
            self.assertEqual(replay(self.control).checksum(), j.checksum())
            self.assertFalse(j.items("action"))

        self.drive(run, **self.options(lambda: owner.reviews() if owner else ()))
