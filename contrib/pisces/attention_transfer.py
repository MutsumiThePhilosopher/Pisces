"""Probe visual attention on installed documents with separately injected notices."""

import hashlib
import json
from pathlib import Path
import re
import shutil

from playwright.sync_api import sync_playwright
from sklearn.ensemble import ExtraTreesRegressor

from document_exploration import HEIGHT, ORIGIN, WIDTH, feature, install_routes, render, sources
from visual_attention import focus, read_regions


def restore(page, evidence, files):
    x, y = [], []
    frames = {}
    for doc, point, delta, _ in evidence["training"]:
        if doc not in frames:
            assert hashlib.sha256(files[doc].read_bytes()).hexdigest() == evidence["source_hashes"][doc]
            page.goto(ORIGIN + doc)
            frames[doc] = render(page)
        x.append(feature(frames[doc], [point])[0])
        y.append(delta)
    return ExtraTreesRegressor(n_estimators=48, max_features=.15, random_state=32, n_jobs=1).fit(x, y)


def reason(packets):
    # Narrow downstream question, with no access to pixels or the page.
    numbers = [n for packet in packets for n in re.findall(r"Review build ([0-9]{4})\b", packet["text"])]
    return numbers[0] if len(set(numbers)) == 1 else None


def replay(page):
    files = sources()
    install_routes(page, files)
    evidence = json.loads(Path(__file__).with_name("evidence").joinpath("document-exploration.json").read_text())
    model = restore(page, evidence, files)
    results = []
    for i, group in enumerate(evidence["evaluation"].values()):
        for j, (doc, *_rest) in enumerate(group["observed"][:4]):
            page.goto(ORIGIN + doc)
            before = render(page)
            label = str(6401 + i*100 + j)
            x = (i * 73 + j * 91) % 340
            y = (i * 93 + j * 107) % 390
            # Only the evaluation harness injects a new visual event.
            page.evaluate("""([x,y,n]) => {
                const box=document.createElement('aside')
                box.style.cssText='position:fixed;z-index:9999;background:#19334a;color:white;'+
                    'padding:15px;font:20px Arial;border:0;left:'+x+'px;top:'+y+'px'
                box.textContent='Review build '+n
                document.body.appendChild(box)
            }""", [x, y, label])
            now = render(page)
            selected = list(read_regions(focus(now, before, model)))
            static = list(read_regions(focus(now, None, model)))
            assert selected[1:] == static
            assert not any(p["source"] == "change" for p in focus(now, now, model))
            results.append(dict(document=doc, expected=label, answer=reason(selected),
                                without_history=reason(static), regions=selected))
    return dict(trials=len(results), hits=sum(row["answer"] == row["expected"] for row in results),
                without_history=sum(row["without_history"] == row["expected"] for row in results),
                cases=results)


if __name__ == "__main__":
    with sync_playwright() as driver:
        browser = driver.chromium.launch(executable_path=shutil.which("chromium"), headless=True)
        page = browser.new_page(viewport={"width": WIDTH, "height": HEIGHT}, java_script_enabled=False)
        print(json.dumps(replay(page), indent=2))
        browser.close()
