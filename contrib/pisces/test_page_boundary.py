"""Compare identical pixels on separate offline documents."""
from contextlib import nullcontext
from io import BytesIO
import json
import shutil
import unittest

from PIL import Image
from playwright.sync_api import sync_playwright

from frame_click import FrameClick


def experiment():
    with sync_playwright() as driver:
        browser = driver.chromium.launch(executable_path=shutil.which("chromium"), headless=True)
        page = browser.new_page(viewport=dict(width=160, height=100), offline=True)

        def navigate(name, reload=False):
            html = f"""<style>body{{margin:0}}button{{width:100%;height:100%;background:#aad}}</style>
                <button onclick="window.effect='{name}'">Open</button>"""
            if reload:
                page.reload()
            else:
                page.goto("about:blank")
            page.set_content(html)

        def capture():
            image = Image.open(BytesIO(page.screenshot())).convert("RGB")
            return *image.size, image.tobytes()

        results = {}
        for arm in ("pixels", "replacement", "reload", "round_trip", "stable", "renew", "detached", "same_document"):
            navigate("first")
            frame = capture()
            gate = FrameClick(capture, page.mouse.click)
            guard = nullcontext() if arm == "pixels" else gate.watch_page(page)
            with guard:
                def propose():
                    grant = gate.grant("fixture", frame, (0, 0, 160, 100), 10)
                    return gate.propose("fixture", grant, 60, 50)
                ticket = propose()
                if arm == "reload":
                    navigate("first", reload=True)
                elif arm == "same_document":
                    page.evaluate("() => {document.querySelector('button').onclick=()=>window.effect='second'}")
                elif arm not in ("stable", "detached"):
                    navigate("second")
                    if arm == "round_trip":
                        navigate("first")
                assert frame == capture()
                if arm == "renew":
                    assert gate.apply("fixture", ticket) == "not_pending"
                    ticket = propose()
                if arm != "detached":
                    status = gate.apply("fixture", ticket)
            if arm == "detached":
                status = gate.apply("fixture", ticket)
            results[arm] = dict(status=status, effect=page.evaluate("window.effect || null"))
        browser.close()
        return results


class PageBoundary(unittest.TestCase):
    def test_same_pixels(self):
        result = experiment()
        self.assertEqual(result["pixels"], dict(status="acknowledged", effect="second"))
        self.assertEqual(result["same_document"], dict(status="acknowledged", effect="second"))
        for arm in ("replacement", "reload", "round_trip", "detached"):
            self.assertEqual(result[arm], dict(status="not_pending", effect=None))
        self.assertEqual(result["stable"], dict(status="acknowledged", effect="first"))
        self.assertEqual(result["renew"], dict(status="acknowledged", effect="second"))


if __name__ == "__main__":
    print(json.dumps(experiment(), indent=2))
