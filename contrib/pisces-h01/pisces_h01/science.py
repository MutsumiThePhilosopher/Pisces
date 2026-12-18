"""Optional public science headlines. Fixed feed only. No link resolution, cookies or recursive XML."""
from email.utils import parsedate_to_datetime
import html
import re
import unicodedata
from xml.parsers.expat import ParserCreate, ExpatError

from .codec import (Rejected, array, canonical, fields, number, public_data, require)

MAX_BODY = 1024**2
BANNED = re.compile(r"(?i)https?[:/]|www\.|[\w.-]+@[\w.-]+|[<>\x60$\\]|"
                    r"\d{7,}|(?:javascript|file|data):|\S{130}")


def validate(lines, fetched):
    """No executable blocks, markup, identifiers, connection strings or outbound request targets."""
    require(len(canonical(lines).encode()) <= 6100, "article_limit")
    for item in array(lines, 3, 1):
        fields(item, ("headline", "summary", "published_ms"))
        number(item["published_ms"], 0, fetched+3600000, integer=True)
        for key, maximum in (("headline", 190), ("summary", 510)):
            s = item[key]
            require(type(s) is str and s.isprintable() and 1 <= len(s) <= maximum
                    and s == " ".join(s.split()) and s == unicodedata.normalize("NFKC", s)
                    and not BANNED.search(s), "untrusted_prose")
            public_data(s)
    return lines


def prose(text, maximum):
    s = " ".join(unicodedata.normalize("NFKC", html.unescape(text)).split())
    require(len(s) <= 8192 and s.isprintable() and not BANNED.search(s), "untrusted_prose")
    public_data(s)
    return s if len(s) <= maximum else s[:maximum-1].rstrip() + "…"


def summaries(raw, fetched):
    """Copy only direct text children in rss/channel/item. Ignore embedded documents."""
    require(type(raw) is bytes and 0 < len(raw) <= MAX_BODY, "rss_size")
    items, path, seen = [], [], 0
    base = ["rss", "channel", "item"]
    take = ("title", "pubDate", "description")
    parser = ParserCreate(encoding="UTF-8")

    def reject(*_):
        raise Rejected("rss_declaration")

    def open_tag(tag, attrs):
        nonlocal seen
        seen += 1
        require(seen <= 16000 and len(path) < 20 and len(attrs) <= 64, "rss_complexity")
        path.append(tag)
        if path == base:
            require(len(items) < 128, "rss_entries")
            items.append({})
        elif path[:-1] == base and tag in take:
            require(tag not in items[-1], "repeated_tag")
            items[-1][tag] = []
        elif path[:3] == base and len(path) > 4 and path[3] in take:
            reject()

    def add(text):
        if path[:-1] == base and path[-1] in take:
            items[-1][path[-1]].append(text)

    def close_tag(tag):
        require(path.pop() == tag, "rss_tag")

    parser.StartElementHandler = open_tag
    parser.CharacterDataHandler = add
    parser.EndElementHandler = close_tag
    parser.StartDoctypeDeclHandler = parser.EntityDeclHandler = reject
    parser.ExternalEntityRefHandler = parser.ProcessingInstructionHandler = reject
    try:
        parser.Parse(raw, True)
    except ExpatError:
        raise Rejected("rss_xml") from None
    output = []
    for row in items:
        try:
            when = "".join(row["pubDate"]).strip()
            require(1 <= len(when) <= 80 and when.isascii(), "rss_time")
            dt = parsedate_to_datetime(when)
            require(dt.tzinfo is not None, "rss_zone")
            item = dict(published_ms=int(dt.timestamp()*1000),
                        headline=prose("".join(row["title"]), 190),
                        summary=prose("".join(row["description"]), 510))
            validate(output+[item], fetched)
        except (ValueError, KeyError, TypeError, OverflowError, OSError):
            continue
        output.append(item)
        if len(output) == 3:
            break
    return validate(output, fetched)
