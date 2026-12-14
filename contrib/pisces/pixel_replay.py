"""Isolated one-click experiment. The learner receives no DOM or semantic labels."""

from collections import Counter
import hashlib
from io import BytesIO
from PIL import Image
import json
from pathlib import Path
import shutil

from playwright.sync_api import sync_playwright

from pixel_observer import Observer, regions

ROOT = Path(__file__).parent
CONDITIONS = ("same", "moved", "restyled", "renamed", "swapped")


def reset(page, seed, condition):
    page.mouse.move(0, 0)
    page.evaluate("""([seed, condition]) => {
        document.body.style.cssText = ''
        document.querySelector('#variant').textContent = ''
        practice(100000+seed, condition, seed)
        if (condition === 'moved' || condition === 'restyled') {
            document.body.style.marginTop = (20+seed%70)+'px'
            document.body.style.maxWidth = (340+seed%95)+'px'
            document.querySelector('#variant').textContent =
                'button {margin:16px 0; padding:16px 24px}' +
                (condition === 'restyled' ? 'button {font: bold 18px serif; color:#183357}' : '')
        }
    }""", [seed, condition])
    page.evaluate("document.fonts.ready")
    return page.screenshot()


def run(page):
    observer = Observer()
    counts = Counter()
    for seed in range(30, 42):
        before = reset(page, seed, "same")
        rows = regions(before)
        assert len(rows) == 3, (seed, [point for point, _ in rows])
        point, descriptor = rows[seed % len(rows)]
        page.mouse.click(*point)
        observer.observe(descriptor, page.screenshot())
        counts[observer.memory[-1][1]] += 1
    report = {"training_observed_rows": dict(counts), "cases": {}}
    for condition in CONDITIONS:
        page.set_content((ROOT / "messenger_fixture.html").read_text() + '<style id="variant"></style>')
        reset(page, 12999, "same")
        totals = Counter()
        traces = []
        for seed in range(13100, 13118):
            before = reset(page, seed, "same" if condition == "swapped" else condition)
            point = observer.choose(before)
            rows = regions(before)
            # Score only after prediction. DOM names and truth stay in the harness.
            correct = page.evaluate("""() => [...document.querySelectorAll('button')].findIndex(
                b=>b.innerText==='查找' || b.innerText==='发现')""")
            if condition == "swapped":
                page.evaluate("""() => {
                    const buttons = [...document.querySelectorAll('button')]
                    const a = buttons.find(b=>b.innerText==='查找')
                    const b = buttons.find(b=>b.innerText==='最近')
                    ;[a.onclick,b.onclick]=[b.onclick,a.onclick]
                }""")
                correct = page.evaluate("""() => [...document.querySelectorAll('button')].findIndex(
                    b=>b.innerText==='最近')""")
            totals["first_position_hits"] += int(correct == 0)
            if point is None:
                label = "abstain"
            else:
                page.mouse.click(*point)
                heading = page.get_by_role("heading").inner_text()
                label = "opened" if heading == "联系人" else "other"
            totals[label] += 1
            traces.append([seed, correct, len(rows), point, label, hashlib.sha256(Image.open(BytesIO(before)).tobytes()).hexdigest()])
        report["cases"][condition] = {"counts": dict(totals), "traces": traces}
    assert [r[-1] for r in report["cases"]["same"]["traces"]] == [
        r[-1] for r in report["cases"]["swapped"]["traces"]], report["cases"]["same"]["counts"]
    return report


if __name__ == "__main__":
    with sync_playwright() as driver:
        browser = driver.chromium.launch(executable_path=shutil.which("chromium"), headless=True)
        page = browser.new_page(viewport={"width": 640, "height": 640}, offline=True)
        page.set_content((ROOT / "messenger_fixture.html").read_text() + '<style id="variant"></style>')
        print(json.dumps(run(page), indent=2))
        browser.close()
