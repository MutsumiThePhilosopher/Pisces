"""Replay browser-rendered frames at matched phases and measure dispatch outcomes."""

from io import BytesIO
import json
import shutil
from time import process_time_ns

import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright

from frame_click import FrameClick
from visual_latch import VisualLatch
from visual_curiosity import VisualCuriosity


def render():
    with sync_playwright() as driver:
        browser = driver.chromium.launch(executable_path=shutil.which("chromium"), headless=True)
        page = browser.new_page(viewport=dict(width=240, height=120), offline=True)
        frames = {}
        for name, style in (("quiet","display:none"), ("dialog","inset:20px;background:#c44"),
                            ("dot","left:1px;top:1px;width:1px;height:1px;background:#000"),
                            ("faint","inset:20px;background:#eeffee"),
                            ("large","inset:0;background:#348")):
            page.set_content(f'<body style="background:#fff"><aside style="position:absolute;{style}"></aside>')
            image = Image.open(BytesIO(page.screenshot())).convert("RGB")
            frames[name] = (*image.size, image.tobytes())
        browser.close()
    return frames


def replay(frames, mode, start, duration, signal="dialog", distractor=False):
    base = frames["quiet"]
    sent = []
    gate = FrameClick(lambda: base, lambda x,y: sent.append((x,y)), clock=lambda: 0)
    latch = VisualLatch(gate, capacity=2 if mode in ("pair", "both") else 1,
                        threshold=8 if mode in ("sensitive", "both") else 24)
    latch.feed(base)
    latch.read()
    grant = gate.grant("pisces", base, (40,40,160,80), 10)
    ticket = gate.propose("pisces", grant, 60, 50)
    seen = False
    samples = reads = views = 0
    slow = VisualCuriosity()
    def inspect(image):
        w, h, pixels = image
        slow.observe(np.frombuffer(pixels, dtype=np.uint8).reshape(h, w, 3))
    inspect(base)
    for tick in range(1, 17):
        if mode == "sparse" and tick % 8:
            continue
        frame = frames[signal] if start <= tick < start+duration else base
        if distractor and tick == 1:
            frame = frames["large"]
        samples += 1
        if mode in ("latched", "pair", "sensitive", "both"):
            latch.feed(frame)
        else:
            gate.observe(frame)
        if tick % 8 == 0 or mode == "full":
            reads += 1
            history = []
            if mode in ("latched", "pair", "sensitive", "both"):
                sample = latch.read()
                history = sample.get("history", [sample["past"]] if sample["past"] else [])
            for image in [*history, frame]:
                inspect(image)
                views += 1
                seen |= image == frames[signal]
    result = gate.apply("pisces", ticket)
    assert bool(sent) == (result == "acknowledged")
    return dict(seen=seen, blocked=not sent, samples=samples, reads=reads, views=views)


def experiment(frames):
    report, costs = {}, {}
    for mode in ("sparse", "latest", "latched", "full"):
        begin = process_time_ns()
        results = {}
        for signal in ("dialog", "dot", "faint"):
            for length in (1, 2, 4, 8):
                rows = [replay(frames, mode, phase, length, signal) for phase in range(1,9)]
                results[f"{signal}-{length}"] = dict(seen=sum(r["seen"] for r in rows),
                    blocked=sum(r["blocked"] for r in rows), samples=rows[0]["samples"], reads=rows[0]["reads"], total_views=sum(r["views"] for r in rows))
        results["quiet"] = replay(frames, mode, 2, 0)
        results["larger_distractor"] = replay(frames, mode, 4, 1, distractor=True)
        report[mode] = results
        costs[mode] = dict(trials=98, process_ms=round((process_time_ns()-begin)/1e6, 3))
    return report, costs


if __name__ == "__main__":
    import sys
    report, costs = experiment(render())
    print(json.dumps(report, indent=2))
    print(json.dumps(costs), file=sys.stderr)
