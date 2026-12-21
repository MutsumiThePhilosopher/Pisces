"""Competing native writers must neither stop a clean log nor mask a torn one."""

import os
from unittest.mock import patch
from uuid import uuid4

from support import Case

from pisces_h01 import adapter
from pisces_h01.codec import Fault
from pisces_h01.runtime import replay


class ConcurrentTail(Case):
    def setUp(self):
        super().setUp()
        self.target = adapter.Adapter(self.control)
        self.notice = {
            "step_id": str(uuid4()),
            "type": "observation",
            "source": "monolith",
            "content": "Checked.",
        }

    def test_native_append_between_seek_and_tail_read(self):
        # Force exactly one real append at the byte boundary, with either
        # the old seek/read or the position-independent implementation.
        plain = adapter.plain_file
        pread = os.pread
        calls = []

        def concurrent():
            if not calls:
                calls.append(
                    self.native.append(
                        "observation", source="monolith", content="A new record."
                    )
                )

        def open_file(path):
            f = plain(path)
            seek = f.seek

            def interleave(offset, whence=os.SEEK_SET):
                result = seek(offset, whence)
                if offset == -1 and whence == os.SEEK_END:
                    concurrent()
                return result

            f.seek = interleave
            return f

        def read(fd, length, offset):
            concurrent()
            return pread(fd, length, offset)

        with (
            patch.object(adapter, "plain_file", open_file),
            patch.object(os, "pread", read),
        ):
            self.assertEqual(self.target.publish(self.notice), self.notice["step_id"])
        self.assertEqual(len(calls), 1)
        self.assertEqual(
            [r["content"] for r in self.native.rows("observation")][-2:],
            ["A new record.", "Checked."],
        )
        self.assertFalse(replay(self.control)["faults"])

    def test_many_writes_of_one_record_are_read_once(self):
        with adapter.plain_file(self.target.path) as f:
            full = f.readline()
            f.seek(0, os.SEEK_END)
            with self.target.path.open("ab") as out:
                out.write(full[:20])
            # Split on a UTF-8 or JSON boundary. The parser must see a
            # complete line, preserving the exact digest and end offset.
            start = f.tell()
            read = f.readline

            def interleave(n):
                part = read(n)
                if part == full[:20]:
                    with self.target.path.open("ab") as out:
                        out.write(full[20:])
                return part

            f.readline = interleave
            _, left, right, digest = adapter.line(f)
            self.assertEqual((left, right), (start, start + len(full)))
            self.assertEqual(digest, adapter.hashlib.sha256(full).hexdigest())
            self.assertIsNone(adapter.line(f))

    def test_publish_waits_only_for_incomplete_write_before_submission(self):
        fragment = b'{"type":"observation"'
        with self.target.path.open("ab") as out:
            out.write(fragment)
        initial = self.target.path.read_bytes()
        with patch.object(adapter, "_traj") as run:
            with self.assertRaisesRegex(Fault, "^partial_log$"):
                self.target.publish(self.notice)
            run.assert_not_called()
        self.assertEqual(initial, self.target.path.read_bytes())
        with adapter.plain_file(self.target.path) as f:
            f.seek(len(initial) - len(fragment))
            with self.assertRaisesRegex(Fault, "^partial_or_oversized_log$"):
                adapter.line(f)

    def test_completed_tail_can_resume_but_does_not_retry_unknown_append(self):
        native = adapter._traj
        with self.target.path.open("ab") as out:
            out.write(b'{"type":"observation","step_id":"' + str(uuid4()).encode())

        def finish(_):
            with self.target.path.open("ab") as out:
                out.write(b'","ts":"2026-01-01T00:00:00Z"}\n')

        def lost(*args, **kwargs):
            native(*args, **kwargs)
            raise Fault("traj_unavailable")

        with (
            patch.object(adapter.time, "sleep", side_effect=finish) as retry,
            patch.object(adapter, "_traj", side_effect=lost) as writer,
            self.assertRaisesRegex(Fault, "^traj_unavailable$"),
        ):
            self.target.publish(self.notice)
        retry.assert_called_once()
        writer.assert_called_once()
        self.assertEqual(
            self.target.path.read_bytes().count(self.notice["step_id"].encode()), 1
        )
        self.assertFalse(replay(self.control)["faults"])

    def test_oversized_and_malformed_still_fail(self):
        from io import BytesIO

        with patch.object(adapter, "LINE_MAX", 32):
            with self.assertRaisesRegex(Fault, "partial_or_oversized"):
                adapter.line(BytesIO(b"x" * 34 + b"\n"))
            with self.assertRaisesRegex(Fault, "malformed_log"):
                adapter.line(BytesIO(b"nonsense\n"))
