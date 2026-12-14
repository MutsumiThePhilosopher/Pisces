"""Exercise RGB frame changes and a real offline browser click."""

from io import BytesIO
import json
import shutil
import unittest

from frame_click import FrameClick


class FrameTests(unittest.TestCase):
    def setUp(self):
        self.frame = (8, 6, bytes(144))
        self.t = 0
        self.sent = []
        self.gate = FrameClick(lambda: self.frame, lambda x,y: self.sent.append((x,y)), lambda: self.t)
        self.grant = self.gate.grant("pisces", self.frame, [2,1,6,5], 5)
        self.ticket = self.gate.propose("pisces", self.grant, 2, 1)

    def test_limits(self):
        for x,y in ((True,1), (2,1.0), (6,2), (3,5), (-1,2), (2,0)):
            self.assertIsNone(self.gate.propose("pisces", self.grant, x, y))
        self.assertIsNone(self.gate.propose("other", self.grant, 2, 1))
        self.assertEqual(self.gate.apply("other", self.ticket), "not_pending")
        self.assertEqual(self.gate.apply("pisces", self.ticket), "acknowledged")
        self.assertEqual(self.gate.apply("pisces", self.ticket), "not_pending")
        self.assertEqual(self.sent, [(2,1)])

    def test_same_bytes_different_shape(self):
        self.frame = (6, 8, bytes(144))
        self.assertEqual(self.gate.apply("pisces", self.ticket), "frame_changed")
        self.assertIsNone(self.gate.propose("pisces", self.grant, 2, 1))

    def test_bad_capture(self):
        self.frame = (8, 6, b"short")
        self.assertEqual(self.gate.apply("pisces", self.ticket), "capture_failed")
        self.assertFalse(self.sent)

    def test_replacement(self):
        def capture():
            self.gate.attach(lambda: self.frame, self.gate.send)
            return self.frame
        self.gate.capture = capture
        self.assertEqual(self.gate.apply("pisces", self.ticket), "superseded")
        self.gate.grant("pisces", self.frame, (0,0,8,6), 5)
        self.assertIsNone(self.gate.propose("pisces", self.grant, 2, 1))
        self.assertFalse(self.sent)

    def test_expiry(self):
        def capture():
            self.t += 5
            return self.frame
        self.gate.capture = capture
        self.assertEqual(self.gate.apply("pisces", self.ticket), "expired")
        self.assertFalse(self.sent)

    def test_ambiguous(self):
        def send(x,y):
            self.sent.append((x,y))
            raise TimeoutError()
        self.gate.send = send
        self.assertEqual(self.gate.apply("pisces", self.ticket), "outcome_unknown")
        self.assertEqual(self.gate.apply("pisces", self.ticket), "not_pending")
        self.assertEqual(len(self.sent), 1)

    def test_unseen_transition(self):
        self.frame = (8, 6, bytes([99])*144)
        self.frame = (8, 6, bytes(144))
        self.assertEqual(self.gate.apply("pisces", self.ticket), "acknowledged")
        self.assertEqual(self.sent, [(2,1)])

    def test_dialog_returns(self):
        self.assertTrue(self.gate.observe(self.frame))
        self.assertFalse(self.gate.observe((8, 6, bytes([99])*144)))
        self.assertFalse(self.gate.observe(self.frame))
        self.assertIsNone(self.gate.propose("pisces", self.grant, 2, 1))
        self.assertFalse(self.sent)

    def test_browser(self):
        results = experiment()
        self.assertEqual(results.pop("unseen"), dict(status="acknowledged", count=1))
        self.assertEqual(results, dict(overlay="frame_changed", restored="not_pending",
                                          fresh="acknowledged", duplicate="not_pending",
                                          before=0, after=1, changed=True))


def experiment():
    from PIL import Image
    from playwright.sync_api import sync_playwright
    with sync_playwright() as driver:
        browser = driver.chromium.launch(executable_path=shutil.which("chromium"), headless=True)
        page = browser.new_page(viewport=dict(width=240, height=120), offline=True)
        page.set_content("""<style>button,aside{position:absolute;inset:20px;background:#efc}</style>
            <button onclick="this.style.background='#58f'">A</button>
            <aside hidden style="background:#c44">B</aside>
            <script>window.clicks=0;document.addEventListener('click',()=>window.clicks++)</script>""")
        def capture():
            im = Image.open(BytesIO(page.screenshot())).convert("RGB")
            return (*im.size, im.tobytes())
        gate = FrameClick(capture, page.mouse.click)
        initial = capture()
        def propose():
            grant = gate.grant("pisces", initial, (40,40,160,80), 10)
            return gate.propose("pisces", grant, 60, 50)
        def overlay(show):
            page.evaluate("v=>document.querySelector('aside').hidden=!v", show)
        result = {}
        ticket = propose()
        overlay(True)
        result["overlay"] = gate.apply("pisces", ticket)
        overlay(False)
        ticket = propose()
        overlay(True)
        gate.observe(capture())
        overlay(False)
        assert capture() == initial
        result["restored"] = gate.apply("pisces", ticket)
        result["before"] = page.evaluate("window.clicks")
        ticket = propose()
        result["fresh"] = gate.apply("pisces", ticket)
        result["duplicate"] = gate.apply("pisces", ticket)
        result["after"] = page.evaluate("window.clicks")
        result["changed"] = capture() != initial
        page.evaluate("document.querySelector('button').style.background=''")
        page.mouse.move(0, 0)
        page.evaluate("document.activeElement.blur()")
        initial = capture()
        ticket = propose()
        overlay(True)
        assert capture() != initial  # The grader observes this, the gate does not.
        overlay(False)
        assert capture() == initial
        result["unseen"] = dict(status=gate.apply("pisces", ticket),
                                count=page.evaluate("window.clicks")-result["after"])
        browser.close()
        return result


if __name__ == "__main__":
    print(json.dumps(experiment(), indent=2))
