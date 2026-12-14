"""Exchange learned hover feedback under identical offline Chromium observations."""

from collections import Counter
import hashlib
import json
import random
import shutil

from playwright.sync_api import sync_playwright

from document_exploration import HEIGHT, ORIGIN, WIDTH, install_routes, render, sources, trial
from hover_learning import ClickMemory, ROOT, learn
from hover_replay import response


def states():
    training = json.loads((ROOT / "hover-first.json").read_text())["cases"]
    original = learn(training)
    # Keep the observations fixed and permute outcomes between equally sized groups.
    n = min(map(len, original.outcomes.values()))
    if n == 0:
        raise ValueError("both feedback classes required")
    examples = [(signal, outcome) for signal in (False, True) for outcome in original.outcomes[signal][:n]]
    memories = {name: ClickMemory() for name in ("observed", "exchanged", "reordered", "empty")}
    for signal, outcome in examples:
        memories["observed"].observe(signal, outcome)
        memories["exchanged"].observe(not signal, outcome)
    for signal, outcome in reversed(examples):
        memories["reordered"].observe(signal, outcome)
    return memories


def evaluate(browser):
    files = sources()
    cases = json.loads((ROOT / "hover-held.json").read_text())["cases"]
    memories = states()
    rows = []
    for i, case in enumerate(cases):
        doc, points = case["doc"], case["points"][:6]
        if hashlib.sha256(files[doc].read_bytes()).hexdigest() != case["sha256"] or len(points) != 6:
            raise ValueError("document or candidate set changed")
        order = list(memories)
        random.Random(4031+i).shuffle(order)
        outcomes = {}
        reference = None
        for name in order:
            page = browser.new_page(viewport={"width": WIDTH, "height": HEIGHT}, java_script_enabled=False)
            try:
                install_routes(page, files)
                page.goto(ORIGIN + doc)
                initial = render(page)
                signals = response(page, initial, points)
                frame = render(page)
                observation = (hashlib.sha256(frame.tobytes()).hexdigest(), signals)
                if reference is None:
                    reference = observation
                if reference != observation or initial.tobytes() != frame.tobytes():
                    raise ValueError(f"unmatched observation on {doc} in {name}")
                index = memories[name].choose(signals)
                hit = None if index is None else trial(page, doc, points[index], frame)[1]
                outcomes[name] = dict(index=index, navigation=hit)
            finally:
                page.close()
        rows.append(dict(doc=doc, frame=reference[0], signals=reference[1], points=points, outcomes=outcomes))
    return dict(documents=len(rows), summaries=summarize(rows), cases=rows)


def summarize(rows):
    result = Counter()
    for row in rows:
        arms = row["outcomes"]
        a, b = arms["observed"], arms["exchanged"]
        result["both_clicked"] += int(a["index"] is not None and b["index"] is not None)
        result["different_decision"] += int(a["index"] != b["index"])
        result["order_changed_decision"] += int(a["index"] != arms["reordered"]["index"])
        result["order_changed_effect"] += int(a["navigation"] != arms["reordered"]["navigation"])
        for name, entry in arms.items():
            result[name+"_clicked"] += int(entry["index"] is not None)
            result[name+"_navigated"] += int(entry["navigation"] is True)
    return result


if __name__ == "__main__":
    with sync_playwright() as driver:
        browser = driver.chromium.launch(executable_path=shutil.which("chromium"), headless=True)
        try:
            print(json.dumps(evaluate(browser), indent=2))
        finally:
            browser.close()
