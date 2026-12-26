"""Read and replace synthetic files with the production staging path under real RLIMIT_AS."""
from contextlib import contextmanager
import json
from pathlib import Path
import resource
from tempfile import TemporaryDirectory
import tracemalloc
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from pisces_h01.codec import Rejected
from pisces_h01.continuity import stage

from .process_memory_trials import independent_size


PROTOCOL = json.loads(Path(__file__).with_name("stage-memory-protocol.json").read_text())


@contextmanager
def limited_address_space():
    inherited = resource.getrlimit(resource.RLIMIT_AS)
    soft = independent_size() + PROTOCOL["soft_headroom_bytes"]
    if inherited[0] != resource.RLIM_INFINITY and soft > inherited[0]:
        raise RuntimeError("inherited address-space limit below the fixed experimental arm")
    resource.setrlimit(resource.RLIMIT_AS, (soft, inherited[1]))
    try:
        yield
    finally:
        resource.setrlimit(resource.RLIMIT_AS, inherited)


class StageMemory(TestCase):
    def test_small_file_read_and_publication_under_actual_limit(self):
        raw = b"A" * PROTOCOL["input_bytes"]
        replacement = b"B" * len(raw)
        with TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            identity = root / "identity"
            for name in stage.FOLDERS:
                (identity / name).mkdir(parents=True)
            target = identity / "workdir" / "fixture.txt"
            target.write_bytes(raw)
            mount = root / "stage"
            mount.mkdir()
            control = SimpleNamespace(identity=identity)
            fence_calls = []
            receipt = None
            outcome = "read_and_replaced"
            tracemalloc.start()
            try:
                independent = stage.content(target)
                _, peak = tracemalloc.get_traced_memory()
            finally:
                tracemalloc.stop()
            self.assertEqual(independent, raw)
            before = resource.getrlimit(resource.RLIMIT_AS)
            with limited_address_space():
                try:
                    staged = stage.Stage(control, root, mount)
                    (mount / "workdir" / target.name).write_bytes(replacement)
                    plans = staged.compare()
                    staged.validate(plans)
                    plan, = plans
                    receipt = staged.publish(plan, lambda: fence_calls.append("checked"))
                except MemoryError:
                    outcome = "allocation_error"

            readback = target.read_bytes()
            restored = before == resource.getrlimit(resource.RLIMIT_AS)
            evidence = dict(outcome=outcome, peak_traced_bytes=peak, fences=len(fence_calls),
                            headroom_bytes=PROTOCOL["soft_headroom_bytes"], limit_restored=restored,
                            before_sha256=stage.stamp(raw), after_sha256=stage.stamp(readback),
                            receipt=receipt, external_model_calls=0)
            print(json.dumps(evidence, sort_keys=True), flush=True)
            self.assertEqual(outcome, "read_and_replaced")
            self.assertLessEqual(peak, PROTOCOL["peak_traced_bytes_max"])
            self.assertTrue(restored)
            self.assertEqual(fence_calls, ["checked"])
            self.assertEqual(readback, replacement)
            self.assertEqual(receipt, dict(path=stage.stamp(b"workdir/fixture.txt"),
                                           before=stage.stamp(raw), after=stage.stamp(replacement)))

    def test_file_size_links_and_concurrent_length_change(self):
        with TemporaryDirectory() as folder:
            target = Path(folder) / "target"
            link = target.with_name("link")
            link.symlink_to(target)
            with patch.object(stage, "FILE_SIZE", 64):
                target.write_bytes(b"")
                self.assertEqual(stage.content(target), b"")
                target.write_bytes(b"x" * 64)
                self.assertEqual(stage.content(target), b"x" * 64)
                with self.assertRaises(OSError):
                    stage.content(link)
                target.write_bytes(b"x" * 65)
                with self.assertRaisesRegex(Rejected, "stage_size"):
                    stage.content(target)

                plain = stage.plain_file
                for change in (b"x" * 32, b"x" * 8):
                    with self.subTest(size=len(change)):
                        target.write_bytes(b"x" * 16)

                        @contextmanager
                        def mutate_before_read(path):
                            with plain(path) as stream:
                                def read(n):
                                    target.write_bytes(change)
                                    return stream.read(n)

                                yield SimpleNamespace(fileno=stream.fileno, read=read)

                        with patch.object(stage, "plain_file", mutate_before_read):
                            with self.assertRaisesRegex(Rejected, "file_readset_changed"):
                                stage.content(target)

    def test_revoked_publication_keeps_the_old_file(self):
        with TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            identity = root / "identity"
            for name in stage.FOLDERS:
                (identity / name).mkdir(parents=True)
            target = identity / "workdir" / "fixture.txt"
            target.write_bytes(b"old")
            mount = root / "stage"
            mount.mkdir()
            staged = stage.Stage(SimpleNamespace(identity=identity), root, mount)
            (mount / "workdir" / target.name).write_bytes(b"next")
            plan, = staged.compare()
            staged.validate([plan])

            def revoked():
                raise Rejected("role_stopped")

            with self.assertRaisesRegex(Rejected, "role_stopped"):
                staged.publish(plan, revoked)
            self.assertEqual(target.read_bytes(), b"old")
            self.assertEqual(list(target.parent.iterdir()), [target])
