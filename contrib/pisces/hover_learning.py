"""Learn whether to click or stop from prior visual changes and actual navigations."""

from collections import defaultdict
import hashlib
import json
import random
import shutil

import numpy as np
from playwright.sync_api import sync_playwright

from document_exploration import HEIGHT, ORIGIN, WIDTH, install_routes, render, sample_points, sources, trial
from attention_transfer import restore
from hover_replay import ROOT, response, shortlist


class ClickMemory:
    def __init__(self):
        self.outcomes = defaultdict(list)

    def observe(self, signal, success):
        self.outcomes[bool(signal)].append(success)

    def choose(self, signals):
        estimates = []
        for signal in signals:
            values = self.outcomes[bool(signal)]
            estimates.append((1 + sum(values)) / (2 + len(values)))
        if max(estimates, default=0.) <= .5:
            return None
        return int(np.argmax(estimates))


def learn(cases):
    memory = ClickMemory()
    for case in cases:
        for index in sorted(set(case["chosen"].values())):
            arm = next(k for k, v in case["chosen"].items() if v == index)
            memory.observe(case["changes"][index], case["hits"][arm])
    return memory


def evaluate(page):
    files = sources()
    install_routes(page, files)
    archive = json.loads((ROOT / "document-exploration.json").read_text())
    old = json.loads((ROOT / "hover-first.json").read_text())["cases"]
    seen = set(archive["source_hashes"]) | {c["document"] for c in old}
    seen.update(c["doc"] for c in json.loads((ROOT / "idle-document.json").read_text())["pages"])
    model = restore(page, archive, files)
    memory = learn(old)
    cases = []
    available = sorted(doc for doc in files if doc not in seen and doc.endswith(".html"))
    for i, doc in enumerate(available):
        page.goto(ORIGIN + doc)
        frame = render(page)
        points = shortlist(model, frame, sample_points(random.Random(3029+i), 2048), budget=12)
        signals = response(page, frame, points[:6])
        selected = memory.choose(signals)
        chosen = {"static": 0, "six": selected}
        if selected is None:
            signals.extend(response(page, frame, points[6:]))
            selected = memory.choose(signals)
        chosen["extended"] = selected
        observations = {}
        for index in sorted(set(chosen.values()) - {None}):
            page.goto(ORIGIN + doc)
            start = render(page)
            assert np.array_equal(frame, start)
            observations[index] = trial(page, doc, points[index], start)[1]
        cases.append(dict(doc=doc, sha256=hashlib.sha256(files[doc].read_bytes()).hexdigest(),
                          points=points, signals=signals, chosen=chosen,
                          outcomes={k: observations.get(v) for k,v in chosen.items()}))
    groups = {}
    for group in sorted({c["doc"].split("/")[0] for c in cases}):
        part = [c for c in cases if c["doc"].startswith(group+"/")]
        groups[group] = {}
        for arm in ("static", "six", "extended"):
            outcomes = [c["outcomes"][arm] for c in part]
            cost = sum(0 if arm == "static" else 6 if arm == "six" else len(c["signals"]) for c in part)
            groups[group][arm] = dict(hits=outcomes.count(True), misses=outcomes.count(False),
                                     abstained=outcomes.count(None), hovers=cost)
    return dict(training={str(k): [sum(v), len(v)] for k,v in memory.outcomes.items()},
                summary=groups, cases=cases)


if __name__ == "__main__":
    with sync_playwright() as driver:
        browser = driver.chromium.launch(executable_path=shutil.which("chromium"), headless=True)
        page = browser.new_page(viewport={"width": WIDTH, "height": HEIGHT}, java_script_enabled=False)
        print(json.dumps(evaluate(page), indent=2))
        browser.close()
