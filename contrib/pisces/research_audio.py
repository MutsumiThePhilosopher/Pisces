"""Generate a research question from measured regressions and search public manuals."""

import argparse
from datetime import datetime, timezone
import hashlib
from html.parser import HTMLParser
import json
from pathlib import Path
import re
import urllib.request as web
from urllib.parse import urljoin, urlsplit

ROOT = Path(__file__).parent
INDEX = "https://docs.scipy.org/doc/scipy/reference/signal.html"
VOCABULARY = {"speed": ["sample rate", "resample", "resampling", "sampling rate"],
              "noisy": ["noise", "denoise", "wiener", "median"]}


def question(rows):
    rates = {name: counts.get("correct", 0) / sum(counts.values())
             for name, row in rows.items() if name != "novel"
             for counts in [row["counts"]] if sum(counts.values())}
    if "ordinary" not in rates:
        return None
    deficits = {k: rates["ordinary"] - v for k, v in rates.items() if k in VOCABULARY}
    if not deficits or max(deficits.values()) < .1:
        return None
    key = max(deficits, key=deficits.get)
    return dict(topic=key, accuracy=rates, gap=deficits[key], terms=VOCABULARY[key],
                question=f"Which signal transformations could recover recognition under {key} changes?")


class Text(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []
        self.parts = []
        self.skip = False

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style"):
            self.skip = True
        if tag == "a":
            self.links.append(dict(attrs).get("href", ""))

    def handle_endtag(self, tag):
        if tag in ("script", "style"):
            self.skip = False

    def handle_data(self, text):
        if not self.skip:
            self.parts.append(text.strip())


class NoRedirect(web.HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def fetch(url):
    if url != INDEX and not re.fullmatch(
            r"https://docs\.scipy\.org/doc/scipy/reference/generated/scipy\.signal\.[A-Za-z0-9_]+\.html", url):
        raise ValueError("outside public manual")
    with web.build_opener(NoRedirect).open(url, timeout=15) as reply:
        raw = reply.read(2000001)
        if len(raw) > 2000000 or reply.headers.get_content_type() != "text/html":
            raise ValueError("unexpected manual response")
    parser = Text()
    parser.feed(raw.decode())
    return parser, hashlib.sha256(raw).hexdigest()


def search(topic):
    index, digest = fetch(INDEX)
    links = {urljoin(INDEX, href) for href in (u.split("#", 1)[0] for u in index.links) if
             re.fullmatch(r"generated/scipy\.signal\.\w+\.html", href)}
    def score(url):
        name = urlsplit(url).path.split(".")[-2].lower()
        return sum(term.replace(" ", "_") in name for term in topic["terms"])
    ranked = sorted((url for url in links if score(url)), key=lambda u: (-score(u), u))
    sources = []
    for url in ranked[:3]:
        page, checksum = fetch(url)
        text = " ".join(" ".join(page.parts).split())
        hits = [s for s in re.split(r"(?<=\.) ", text) if any(t in s.lower() for t in topic["terms"])]
        sources.append(dict(url=url, sha256=checksum, excerpts=[h[-340:] for h in hits[:5]]))
    return dict(utc=datetime.now(timezone.utc).isoformat(), index=INDEX, index_sha256=digest,
                candidates=len(links), ranked=ranked, sources=sources)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--online", action="store_true")
    args = parser.parse_args()
    data = json.loads((ROOT / "evidence/sound-validation.json").read_text())
    topic = question(data["0.94"]["results"])
    result = {"gap": topic}
    if topic and args.online:
        result["search"] = search(topic)
    print(json.dumps(result, indent=2))
