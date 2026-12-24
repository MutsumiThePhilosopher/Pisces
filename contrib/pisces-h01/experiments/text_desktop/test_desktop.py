import asyncio
import pathlib
import tempfile
import time
import unittest
from desktop import Application, Desktop, Rejected, Screen
import pyte

class DesktopTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="pisces-text-fixture-")
        self.root = pathlib.Path(self.tmp.name)
        (self.root/"document.txt").write_text("first page\n" + "\n".join(f"visible line {i:02d}" for i in range(1,75)) + "\nlast page\n")
        self.d = Desktop(self.root, [
            Application("shell", ("/bin/bash", "--noprofile", "--norc", "-i")),
            Application("editor", ("/usr/bin/nano", "--ignorercfiles", "note.txt")),
            Application("reader", ("/usr/bin/less", "-X", "document.txt")),
            Application("python", ("/usr/bin/python3", "-q", "-I")),
            Application("unavailable", ("/nonexistent/pisces-app",)),
        ], event_limit=32)

    async def asyncTearDown(self):
        await self.d.close()
        self.tmp.cleanup()

    async def visible(self, predicate, timeout=5):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            s = self.d.observe()
            if predicate(s, "\n".join(s["screen"]["rows"])):
                return s
            await asyncio.sleep(.03)
        self.fail("visible screen predicate failed: " + repr(s))

    async def send(self, *, key=None, text=None):
        s = self.d.observe()
        r = self.d.input(generation=s["generation"], window=s["focus"], revision=s["screen"]["revision"], focus_epoch=s["focus_epoch"], key=key, text=text)
        self.assertEqual(r["status"], "sent")
        await asyncio.sleep(.12)

    async def test_persistent_shell_and_background_observation(self):
        w = self.d.open("shell")
        await self.visible(lambda s,t: "pisces$" in t)
        await self.send(text="export FISH=coherent")
        await self.send(key="ENTER")
        await self.visible(lambda s,t: "pisces$" in t)
        await self.send(text="printf '%s\\n' \"$FISH\"")
        await self.send(key="ENTER")
        await self.visible(lambda s,t: any(line.strip()=="coherent" for line in s["screen"]["rows"]))
        await self.send(text="sleep 1; printf 'ASYNC_DONE\\n'")
        await self.send(key="ENTER")
        before = self.d.observe()["sequence"]
        reader = self.d.open("reader")
        await self.visible(lambda s,t: "first page" in t)
        await asyncio.sleep(1.25)
        # Evaluator-only check BEFORE polling observe: sensor really ran while idle.
        self.assertTrue(any(e["kind"]=="screen" and e["window"]==w and any("ASYNC_DONE" in v for v in e["rows"].values()) for e in self.d.events))
        frames = self.d.observe(since=before)["events"]
        self.assertTrue(any(e["kind"]=="screen" and e["window"]==w and any("ASYNC_DONE" in v for v in e["rows"].values()) for e in frames))
        self.assertEqual(self.d.observe()["focus"], reader)
        self.d.switch(w)
        await self.visible(lambda s,t: any(line.strip()=="ASYNC_DONE" for line in s["screen"]["rows"]))

    async def test_real_fullscreen_editor(self):
        self.d.open("editor")
        await self.visible(lambda s,t: "GNU nano" in t and "note.txt" in t)
        await self.send(text="Pisces text desktop.")
        await self.visible(lambda s,t: "Pisces text desktop." in t)
        await self.send(key="CTRL+O")
        await self.visible(lambda s,t: ("File Name to Write" in t or "Write to File:" in t))
        await self.send(key="ENTER")
        await self.visible(lambda s,t: "Wrote 1 line" in t)
        self.assertEqual((self.root/"note.txt").read_text(), "Pisces text desktop.\n")
        await self.send(key="CTRL+X")
        await self.visible(lambda s,t: s["screen"]["exited"])

    async def test_python_repl_state_across_windows(self):
        w=self.d.open("python")
        await self.visible(lambda s,t: ">>>" in t)
        await self.send(text="a = [2, 3, 5, 7]")
        await self.send(key="ENTER")
        r=self.d.open("reader")
        await self.visible(lambda s,t: "first page" in t)
        self.d.switch(w)
        await self.send(text="sum(a)")
        await self.send(key="ENTER")
        await self.visible(lambda s,t: any(line.strip()=="17" for line in s["screen"]["rows"]))
        self.d.close_window(r)

    async def test_reader_scroll_and_focus(self):
        self.d.open("reader")
        a = await self.visible(lambda s,t: "first page" in t)
        await self.send(key="PGDN")
        b = await self.visible(lambda s,t: "visible line 30" in t)
        self.assertNotEqual(a["screen"]["rows"], b["screen"]["rows"])
        await self.send(text="G")
        await self.visible(lambda s,t: "last page" in t)
        await self.send(text="q")
        await self.visible(lambda s,t: s["screen"]["exited"])

    async def test_stale_focus_and_generation(self):
        w = self.d.open("shell")
        a = await self.visible(lambda s,t: "pisces$" in t)
        await self.send(text="printf 'fresh\\n'")
        with self.assertRaisesRegex(Rejected,"stale_screen"):
            self.d.input(generation=a["generation"],window=w,revision=a["screen"]["revision"],focus_epoch=a["focus_epoch"],key="ENTER")
        self.d.open("reader")
        await self.visible(lambda s,t: "first page" in t)
        with self.assertRaisesRegex(Rejected,"unavailable_or_unfocused"):
            self.d.input(generation=a["generation"],window=w,revision=a["screen"]["revision"],focus_epoch=a["focus_epoch"],key="ENTER")
        with self.assertRaisesRegex(Rejected,"stale_generation"):
            self.d.input(generation="wrong",window=w,revision=0,focus_epoch=0,key="ENTER")
        with self.assertRaisesRegex(Rejected,"application_or_window_limit"):
            self.d.open("unapproved")

    async def test_open_failed_close_and_stale_focus(self):
        w = self.d.open("shell")
        a = await self.visible(lambda s,t: "pisces$" in t)
        with self.assertRaisesRegex(Rejected, "application_open_failed"):
            self.d.open("unavailable")
        r = self.d.open("reader")
        await self.visible(lambda s,t: "first page" in t)
        self.d.close_window(r)
        self.assertEqual(self.d.observe()["focus"], w)
        with self.assertRaisesRegex(Rejected, "stale_focus"):
            self.d.input(generation=a["generation"], window=w, revision=a["screen"]["revision"],
                         focus_epoch=a["focus_epoch"], key="ENTER")
        await self.send(text="echo still_running")
        await self.send(key="ENTER")
        await self.visible(lambda s,t: any(line.strip()=="still_running" for line in s["screen"]["rows"]))

    async def test_bounded_queue_gap(self):
        w = self.d.open("shell")
        await self.visible(lambda s,t: "pisces$" in t)
        for _ in range(40):
            self.d.switch(w)
        s = self.d.observe(since=0)
        self.assertTrue(s["gap"])
        self.assertEqual(s["events"],[])
        self.assertEqual(s["focus"],w)
        self.assertEqual(len(s["screen"]["rows"]),24)

    async def test_alt_buffer(self):
        s=Screen(80,24); stream=pyte.ByteStream(s)
        stream.feed(b"primary\x1b[?1049hother")
        self.assertIn("other",s.display[0]); self.assertNotIn("primary",s.display[0])
        stream.feed(b"\x1b[?1049l")
        self.assertIn("primary",s.display[0]); self.assertNotIn("other",s.display[0])

if __name__=="__main__":
    unittest.main(verbosity=2)
