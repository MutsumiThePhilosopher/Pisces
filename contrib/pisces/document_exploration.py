"""Explore installed documentation through isolated clicks with pixel-only feedback."""

import hashlib
from io import BytesIO
import json
from pathlib import Path
import random
import shutil
from urllib.parse import urlsplit

import numpy as np
from PIL import Image
from playwright.sync_api import Error, sync_playwright
from sklearn.ensemble import ExtraTreesRegressor

GTK = Path("/usr/share/gtk-doc/html")
NPM = Path(shutil.which("npm")).resolve().parents[1] / "docs/output"
WIDTH, HEIGHT = 600, 460
ORIGIN = "https://local.invalid/"


def sources():
    files = {}
    for prefix, folder in (("xfce", GTK / "libxfce4ui"), ("psl", GTK / "libpsl"), ("npm", NPM)):
        for path in sorted(folder.rglob("*")):
            if path.suffix in (".html", ".png", ".css") and path.is_file() and not path.is_symlink():
                files[prefix + "/" + path.relative_to(folder).as_posix()] = path
    return files


def render(page):
    page.mouse.move(0, 0)
    return np.asarray(Image.open(BytesIO(page.screenshot())).convert("RGB"))


def feature(pixels, points):
    # Same raw 13 x 13 RGB receptive field at every location; no coordinates.
    return np.stack([pixels[y-6:y+7, x-6:x+7].ravel() for x, y in points])


def sample_points(rng, n):
    return [(rng.randrange(7, WIDTH-7), rng.randrange(7, HEIGHT-7)) for _ in range(n)]


def trial(page, document, point, before):
    page.mouse.click(*point)
    # A click can replace the document while Chromium is capturing a frame.
    page.wait_for_timeout(50)
    for attempt in range(3):
        try:
            page.wait_for_load_state("load")
            after = render(page)
            break
        except Error:
            if attempt == 2:
                raise
            page.wait_for_timeout(100)
    delta = float(np.abs(before.astype(np.int16) - after).mean()) / 255
    url = urlsplit(page.url)
    changed = page.url.startswith(ORIGIN) and (url.path[1:] != document or bool(url.fragment)) and delta > .001
    return delta, changed


def install_routes(page, files):
    def route(request):
        url = request.request.url
        path = urlsplit(url).path[1:]
        if url.startswith(ORIGIN) and path in files:
            request.fulfill(path=files[path], headers={"Content-Security-Policy":
                            "default-src 'none'; style-src 'self' 'unsafe-inline'; img-src 'self' data:"})
        else:
            if request.request.is_navigation_request():
                request.fulfill(status=204)
            else:
                request.abort()

    page.route("**/*", route)


def experiment(page, files):
    install_routes(page, files)
    train = ["xfce/" + name + ".html" for name in
             ("index", "api-index-full", "ch01", "object-tree", "XfceSMClient", "XfceTitledDialog")]
    groups = {
        "xfce": ["xfce/" + name + ".html" for name in
                 ("XfceClipboardManager", "XfceFilenameInput", "XfceScreensaver", "libxfce4ui-Gtk-Extensions")],
        "psl": [k for k in files if k.startswith("psl/") and k.endswith(".html")],
        "npm": ["npm/commands/npm-" + name + ".html" for name in
                ("access", "install", "config", "publish", "audit", "view", "team", "run")],
    }
    used = train + sum(groups.values(), [])
    assert len(set(used)) == len(used) and all(k in files for k in used) and groups["psl"]
    report = {"source_hashes": {k: hashlib.sha256(files[k].read_bytes()).hexdigest() for k in used},
              "training": [], "evaluation": {}}
    rng = random.Random(194)
    x, y = [], []
    for doc in train:
        for point in sample_points(rng, 40):
            page.goto(ORIGIN + doc)
            before = render(page)
            delta, changed = trial(page, doc, point, before)
            x.append(feature(before, [point])[0])
            y.append(delta)
            report["training"].append([doc, point, round(delta, 7), changed])
    for label, feedback in (("observed", y), ("shuffled", rng.sample(y, len(y)))):
        model = ExtraTreesRegressor(n_estimators=48, max_features=.15, random_state=32, n_jobs=1)
        model.fit(x, feedback)
        for group, docs in groups.items():
            for i, doc in enumerate(docs):
                page.goto(ORIGIN + doc)
                before = render(page)
                points = sample_points(random.Random(1700+i), 2048)
                values = model.predict(feature(before, points))
                for arm, point in [(label, points[int(values.argmax())])] + (
                        [("random", points[0])] if label == "observed" else []):
                    page.goto(ORIGIN + doc)
                    frame = render(page)
                    assert np.array_equal(frame, before), doc
                    delta, changed = trial(page, doc, point, frame)
                    report["evaluation"].setdefault(group, {}).setdefault(arm, []).append(
                        [doc, point, round(delta, 7), changed])
    return report


if __name__ == "__main__":
    with sync_playwright() as driver:
        browser = driver.chromium.launch(executable_path=shutil.which("chromium"), headless=True)
        page = browser.new_page(viewport={"width": WIDTH, "height": HEIGHT}, java_script_enabled=False)
        result = experiment(page, sources())
        print(json.dumps(result, ensure_ascii=False))
        browser.close()
