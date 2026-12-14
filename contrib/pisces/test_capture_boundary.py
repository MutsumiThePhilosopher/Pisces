"""Offline Chromium capture failures during host-side click validation."""
from archive_fixture import needs_fixture
from io import BytesIO
import json
from pathlib import Path
import shutil
import unittest

from PIL import Image
from playwright.sync_api import Error, sync_playwright

from frame_click import FrameClick


def experiment():
    with sync_playwright() as driver:
        browser = driver.chromium.launch(executable_path=shutil.which("chromium"), headless=True)
        page = browser.new_page(viewport=dict(width=160, height=100), offline=True)
        page.set_content("""<style>body{margin:0} button{width:100%;height:100%}</style>
            <button onclick="window.hits++">Open</button><script>window.hits=0</script>""")
        invalid = False

        def capture():
            clip = dict(x=500, y=500, width=20, height=20) if invalid else None
            image = Image.open(BytesIO(page.screenshot(clip=clip))).convert("RGB")
            return *image.size, image.tobytes()

        gate = FrameClick(capture, page.mouse.click)
        with gate.watch_page(page):
            def issue():
                grant = gate.grant("fixture", capture(), (0, 0, 160, 100), 10)
                return grant, gate.propose("fixture", grant, 60, 50)

            grant, ticket = issue()
            invalid = True
            try:
                failure = gate.apply("fixture", ticket)
            except Error:
                failure = "browser_error"
            invalid = False
            retry = gate.apply("fixture", ticket)
            reuse = gate.propose("fixture", grant, 60, 50) is not None
            before = page.evaluate("hits")
            _, fresh = issue()
            renewed = gate.apply("fixture", fresh)
            after = page.evaluate("hits")
        browser.close()
        return dict(failure=failure, retry=retry, reuse=reuse, before=before, renewed=renewed, after=after)


class CaptureBoundary(unittest.TestCase):
    @needs_fixture("capture-boundary.json")
    def test_browser_failure(self):
        row = experiment()
        self.assertEqual(row, dict(failure="browser_error", retry="not_pending", reuse=False,
                                   before=0, renewed="acknowledged", after=1))
        self.assertEqual(row, json.loads(Path(__file__).with_name("evidence").joinpath("capture-boundary.json").read_text()))

    def test_callback_renewal(self):
        frame = (3, 3, bytes(27))
        for renew in (False, True):
            sent, tickets = [], []
            gate = FrameClick(lambda: frame, lambda x, y: sent.append((x, y)))
            grant = gate.grant("a", frame, (0, 0, 3, 3), 10)
            original = gate.propose("a", grant, 1, 1)

            def fail():
                current = gate.grant("a", frame, (0, 0, 3, 3), 10) if renew else grant
                tickets.append(gate.propose("a", current, 2, 2))
                raise RuntimeError("capture interrupted")

            gate.capture = fail
            self.assertEqual(gate.apply("a", original), "capture_failed")
            gate.capture = lambda: frame
            self.assertEqual(gate.apply("a", tickets[0]), "acknowledged" if renew else "not_pending")
            self.assertEqual(sent, [(2, 2)] if renew else [])


if __name__ == "__main__":
    print(json.dumps(experiment(), indent=2))
