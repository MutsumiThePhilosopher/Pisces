"""Before clicking, test whether the local appearance responds to pointer motion."""

from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import shutil

import numpy as np
from playwright.sync_api import sync_playwright

from attention_transfer import restore
from document_exploration import HEIGHT, ORIGIN, WIDTH, feature, install_routes, render, sample_points, sources, trial
from idle_study import assess, plan

ROOT = Path(__file__).parent / "evidence"


def shortlist(model, pixels, points, budget=6):
    scores = model.predict(feature(pixels, points))
    selected = []
    for idx in np.argsort(-scores, kind="stable"):
        x, y = points[idx]
        if all((x-a)**2 + (y-b)**2 > 24**2 for a, b in selected):
            selected.append((x, y))
            if len(selected) == budget:
                break
    return selected


def response(page, pixels, points):
    from io import BytesIO
    from PIL import Image

    observations = []
    for x, y in points:
        page.mouse.move(x, y)
        after = np.asarray(Image.open(BytesIO(page.screenshot())).convert("RGB"))
        box = np.s_[max(0,y-16):y+17, max(0,x-42):x+43]
        difference = np.max(np.abs(after[box].astype(np.int16) - pixels[box]), axis=2)
        observations.append(int((difference > 15).sum()))
    page.mouse.move(0, 0)
    return observations


def diagnose(page, points):
    # Scorer only. Never exposed to the learner or selection procedure.
    return page.evaluate("""points=>points.map(([x,y])=>{
        const el=document.elementFromPoint(x,y)
        return el?.closest('a[href]') ? 'link' : (el?.tagName || 'none')
    })""", points)


def experiment(page):
    files = sources()
    install_routes(page, files)
    archive = json.loads((ROOT / "document-exploration.json").read_text())
    old = json.loads((ROOT / "idle-document.json").read_text())["pages"]
    model = restore(page, archive, files)
    failures = Counter()
    for item in old:
        if not item["outcomes"]["observed"]:
            page.goto(ORIGIN + item["doc"])
            failures[diagnose(page, [item["clicks"]["observed"]])[0]] += 1
    excluded = set(archive["source_hashes"]) | {row["doc"] for row in old}
    available = sorted(k for k in files if k.startswith("npm/commands/") and k.endswith(".html") and k not in excluded)
    docs = random.Random(1747).sample(available, 24)
    cases = []
    for index, doc in enumerate(docs):
        page.goto(ORIGIN + doc)
        before = render(page)
        points = sample_points(random.Random(1860 + index), 2048)
        options = shortlist(model, before, points)
        signals = response(page, before, options)
        chosen = {"static": 0, "hover": int(np.argmax(signals)),
                  "shuffled": int(np.argmax(signals[::-1]))}
        labels = diagnose(page, options)
        results = {}
        for j in sorted(set(chosen.values())):
            page.goto(ORIGIN + doc)
            frame = render(page)
            assert np.array_equal(frame, before)
            results[j] = trial(page, doc, options[j], frame)[1]
        cases.append(dict(document=doc, sha256=hashlib.sha256(files[doc].read_bytes()).hexdigest(),
                          options=options, changes=signals, labels=labels, chosen=chosen,
                          hits={name: results[j] for name, j in chosen.items()}))
    summary = {}
    for arm in ("static", "hover", "shuffled"):
        summary[arm] = sum(row["hits"][arm] for row in cases)
    for control in ("static", "shuffled"):
        pairs = [(row["document"], row["hits"]["hover"], row["hits"][control]) for row in cases]
        candidate = plan([(control, pairs)], set())
        summary["vs_" + control] = assess(candidate, 2) if candidate else None
    return dict(previous_misses=failures, summary=summary, cases=cases)


if __name__ == "__main__":
    with sync_playwright() as driver:
        browser = driver.chromium.launch(executable_path=shutil.which("chromium"), headless=True)
        page = browser.new_page(viewport={"width": WIDTH, "height": HEIGHT}, java_script_enabled=False)
        print(json.dumps(experiment(page), indent=2))
        browser.close()
