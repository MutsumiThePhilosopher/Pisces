"""Independently recheck unresolved browsing and reading contrasts on unseen local pages."""

import hashlib
import json
from pathlib import Path
import random
import shutil

from playwright.sync_api import sync_playwright

from attention_transfer import reason, restore
from document_exploration import HEIGHT, ORIGIN, WIDTH, feature, install_routes, render, sample_points, sources, trial
from idle_study import assess, observations, plan
from visual_attention import focus, read_regions

EVIDENCE = Path(__file__).with_name("evidence")


def replay(page):
    archive = json.loads((EVIDENCE / "document-exploration.json").read_text())
    files = sources()
    install_routes(page, files)
    all_records = list(observations())
    unresolved = set()
    for record in all_records:
        candidate = plan([record], set())
        if candidate and assess(candidate, len(all_records))["finding"] == "unresolved":
            unresolved.add(candidate["topic"])
    assert {"reading/history", "navigation/random", "navigation/shuffled"} <= unresolved
    available = sorted(k for k in files if k.startswith("npm/commands/") and k.endswith(".html")
                       and k not in archive["source_hashes"])
    docs = random.Random(4451).sample(available, 24)
    learned = restore(page, archive, files)
    # Use the same training frames and targets in a randomized pairing.
    shuffled_archive = dict(archive)
    training = [list(row) for row in archive["training"]]
    feedback = [row[2] for row in training]
    random.Random(7081).shuffle(feedback)
    for row, reward in zip(training, feedback, strict=True):
        row[2] = reward
    shuffled_archive["training"] = training
    shuffled = restore(page, shuffled_archive, files)
    pairs = {topic: [] for topic in ("reading/history", "navigation/random", "navigation/shuffled")}
    evidence = []
    for i, doc in enumerate(docs):
        points = sample_points(random.Random(7100+i), 2048)
        page.goto(ORIGIN + doc)
        frame = render(page)
        matrix = feature(frame, points)
        clicks = {"observed": points[int(learned.predict(matrix).argmax())],
                  "shuffled": points[int(shuffled.predict(matrix).argmax())], "random": points[0]}
        outcomes = {}
        for name, point in clicks.items():
            page.goto(ORIGIN + doc)
            current = render(page)
            assert (frame == current).all()
            outcomes[name] = trial(page, doc, point, current)[1]
        for control in ("random", "shuffled"):
            pairs["navigation/" + control].append((doc, outcomes["observed"], outcomes[control]))
        page.goto(ORIGIN + doc)
        before = render(page)
        number = str(8100+i)
        page.evaluate("""([x,y,n]) => {
            const box=document.createElement('aside')
            box.style.cssText='position:fixed;z-index:9999;background:#19334a;color:white;'+
                'padding:15px;font:20px Arial;border:0;left:'+x+'px;top:'+y+'px'
            box.textContent='Review build '+n
            document.body.appendChild(box)
        }""", [(i*73)%340, (i*93)%390, number])
        after = render(page)
        regions = list(read_regions(focus(after, before, learned)))
        with_context = reason(regions)
        without_context = reason([r for r in regions if r["source"] != "change"])
        pairs["reading/history"].append((doc, with_context == number, without_context == number))
        evidence.append(dict(doc=doc, sha256=hashlib.sha256(files[doc].read_bytes()).hexdigest(),
                             clicks=clicks, outcomes=outcomes, expected=number,
                             with_context=with_context, without_context=without_context))
    summaries = {}
    for topic, rows in pairs.items():
        candidate = plan([(topic, rows)], set())
        summaries[topic] = dict(active=sum(a for _, a, _ in rows), reference=sum(b for _, _, b in rows),
                                contrast=assess(candidate, len(pairs)) if candidate else None)
    return dict(summary=summaries, pages=evidence)


if __name__ == "__main__":
    with sync_playwright() as driver:
        browser = driver.chromium.launch(executable_path=shutil.which("chromium"), headless=True)
        page = browser.new_page(viewport={"width": WIDTH, "height": HEIGHT}, java_script_enabled=False)
        print(json.dumps(replay(page), indent=2))
        browser.close()
