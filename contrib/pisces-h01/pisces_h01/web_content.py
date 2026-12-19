"""Bounded, non-executing conversion for the public read worker."""
from __future__ import annotations

import base64
from html.parser import HTMLParser
import re
from urllib.parse import parse_qs, urljoin, urlsplit

from .codec import Rejected, canonical, public_data, require
from .public_read import MAX_RESPONSE, PAGE, address, failure, result

HIDDEN = frozenset(("script", "style", "noscript", "svg", "template", "iframe", "object",
                    "textarea", "select", "form", "canvas", "audio", "video"))
VOID = frozenset(("area", "base", "br", "col", "embed", "hr", "img", "input", "link",
                  "meta", "param", "source", "track", "wbr"))


def clean(raw, limit):
    value = " ".join("".join(ch if ch.isprintable() else " " for ch in raw).split())
    return public_data(value[:limit])


def target(base, href, *, search=False):
    require(isinstance(href, str) and 0 < len(href) < 1800 and not href.startswith("#")
            and href.strip() == href and href.isprintable(), "link")
    raw = urljoin(base, href).split("#", 1)[0]
    parts = urlsplit(raw)
    if search and parts.hostname in ("www.bing.com", "cn.bing.com", "bing.com"):
        # Do not visit a tracking redirect. Retain only the validated public destination.
        require(parts.path == "/ck/a", "search_internal")
        encoded = parse_qs(parts.query, max_num_fields=24).get("u", [])
        require(len(encoded) == 1 and re.fullmatch(r"a1[\w-]{5,900}", encoded[0]), "search_link")
        s = encoded[0][2:]
        raw = base64.urlsafe_b64decode(s + "="*(-len(s)%4)).decode("utf-8").split("#", 1)[0]
    return address(raw)


class Document(HTMLParser):
    def __init__(self, url, search=False):
        super().__init__(convert_charrefs=True)
        self.base, self.search = url, search
        self.stack, self.body, self.title, self.links = [], [], [], []
        self.anchor = None
        self.hidden = self.head = self.h2 = self.used = self.tags = 0

    def handle_starttag(self, tag, attrs):
        self.tags += 1
        require(self.tags <= 25000 and len(self.stack) < 256, "page_complexity")
        a = dict(attrs)
        if tag in VOID:
            return
        hidden = (tag in HIDDEN or "hidden" in a or a.get("aria-hidden") == "true" or
                  re.search(r"(?:display\s*:\s*none|visibility\s*:\s*hidden)", a.get("style") or "", re.I))
        self.stack.append((tag, bool(hidden)))
        self.hidden += int(bool(hidden))
        self.head += int(tag == "title")
        self.h2 += int(tag == "h2")
        if (not self.hidden and tag == "a" and len(self.links) < 8 and
                (not self.search or self.h2) and self.anchor is None):
            try:
                link = target(self.base, a.get("href"), search=self.search)
                if link != self.base and not any(x["url"] == link for x in self.links):
                    self.anchor = (link, [])
            except (ValueError, UnicodeError):
                pass

    def handle_endtag(self, tag):
        if tag in VOID or not any(t == tag for t, _ in self.stack):
            return
        while self.stack:
            t, hidden = self.stack.pop()
            self.hidden -= int(hidden)
            self.head -= int(t == "title")
            self.h2 -= int(t == "h2")
            if t == "a" and self.anchor is not None:
                link, parts = self.anchor
                self.anchor = None
                label = clean(" ".join(parts), 120)
                if label and len(self.links) < 8:
                    self.links.append(dict(title=label, url=link))
            if t == tag:
                break

    def handle_data(self, s):
        if self.hidden or not s.strip():
            return
        if self.head and len(self.title) < 20:
            self.title.append(s[:180])
        elif self.anchor and len(self.anchor[1]) < 30:
            self.anchor[1].append(s[:120])
        if not self.search and not self.head and self.used < PAGE*25:
            self.body.append(s)
            self.used += len(s)


def extract(url, mime, charset, data, *, page=1, search=False, truncated=False):
    if charset not in ("utf-8", "utf8", "us-ascii", "gb2312", "gbk", "gb18030", "iso-8859-1", "big5"):
        return failure("unsupported")
    raw = data.decode(charset, errors="replace")
    if "\x00" in raw:
        return failure("unsupported")
    if mime in ("text/html", "application/xhtml+xml"):
        doc = Document(url, search)
        doc.feed(raw)
        doc.close()
        title = clean(" ".join(doc.title), 180)
        body = clean(" ".join(doc.body), PAGE*13)
        links = doc.links
    elif mime in ("text/plain", "application/json", "text/markdown") and not search:
        body, title, links = clean(raw, PAGE*13), "", []
    else:
        return failure("unsupported")
    if search and not links:
        return failure("no_results")
    start = (page-1)*PAGE
    if start >= len(body) and not (page == 1 and links):
        return failure("page_unavailable")
    packet = dict(status="ok", url=url, title=title, page=page, text=body[start:start+PAGE],
                  links=links, more=page < 12 and len(body) > start+PAGE, untrusted=True,
                  truncated=truncated or len(body) > 12*PAGE)
    while packet["links"] and len(canonical(packet).encode()) >= MAX_RESPONSE-384:
        packet["links"].pop()
        packet["truncated"] = True
    return result(packet)
