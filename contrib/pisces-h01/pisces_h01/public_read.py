"""Opt-in public HTTPS reads. Strict wire types shared by the sandbox and operator."""
from __future__ import annotations

import ipaddress
import re
import unicodedata
from urllib.parse import quote, unquote, urlsplit, urlunsplit, parse_qsl, urlencode

from .codec import Rejected, canonical, fields, number, one, public_data, require, text
from .library import NUMBER, SENSITIVE

MAX_READS = 4
UNLIMITED = "unlimited"
MAX_QUERY_CHARS = 72
MAX_RESPONSE = 16384
MAX_URL = 512
PAGE = 2200
KEY = "HEADLONG_H01_PUBLIC_FD"
BLOCKED = ("local", "localhost", "internal", "localdomain", "localnet", "invalid", "onion", "intranet",
           "corp", "home", "lan", "alt", "test", "arpa", "example", "ts.net", "tailscale.net")
UNSAFE = re.compile(r"(?i)(?:\b(?:password|passwd|cookie|sessionid|secret|ssh-rsa|token|api.key|oauth|"
                    r"client.secret|bearer|authorization|credential|saml|login|signin|logout|signout|"
                    r"subscribe|unsubscribe|webhook|callback)\b|"
                    r"密码|验证码|手机号|订阅链接|住址|身份证|私钥|密钥|[\w.+-]+@[\w.-]+|\d{7}|"
                    r"[a-f0-9]{22,}|[A-Za-z0-9_=-]{37,})")
HOST = re.compile(r"(?:[a-z0-9](?:[a-z0-9-]{0,46}[a-z0-9])?\.){1,6}[a-z]{2,24}")


def safe_text(x):
    item = unicodedata.normalize("NFKC", x)
    require(item.isprintable() and not NUMBER.search(item) and not UNSAFE.search(item), "private_text")
    return public_data(item)


def public_ip(raw):
    addr = ipaddress.ip_address(raw)
    require(addr.is_global and not (addr.is_loopback or addr.is_multicast or addr.is_unspecified
            or addr.is_link_local or addr.is_reserved or addr.is_private), "private_destination")
    if addr.version == 6:
        require(addr in ipaddress.ip_network("2000::/3") and addr.ipv4_mapped is None and
                addr.sixtofour is None and addr.teredo is None and not addr.is_site_local and
                addr not in ipaddress.ip_network("2001::/23") and
                addr not in ipaddress.ip_network("3fff::/20"), "private_destination")
    else:
        require(addr not in ipaddress.ip_network("192.0.0.0/24") and
                addr not in ipaddress.ip_network("192.88.99.0/24"), "private_destination")
    return str(addr)


def address(value):
    """One canonical HTTPS endpoint. Never pass a raw authority to a proxy or a shell."""
    text(value, MAX_URL)
    require(value.startswith("https://") and not any(t in value for t in ("\\", "@", " ", "#"))
            and "%" not in value.split("/", 3)[2], "public_https")
    try:
        parts = urlsplit(value)
        host = (parts.hostname or "").encode("idna").decode("ascii")
        require(parts.netloc.lower() in (parts.hostname, str(parts.hostname)+":443")
                and HOST.fullmatch(host) and len(host) <= 125
                and not any(host == n or host.endswith("."+n) for n in BLOCKED)
                and not host.startswith(("metadata.", "metadata-")), "public_host")
        require(not re.search(r"%(?![a-fA-F0-9]{2})|%(?:2f|5c|3f|26|23|25|3d|40)", value, re.I),
                "url_encoding")
        path = unquote(parts.path, errors="strict") or "/"
        require(path.startswith("/") and not path.startswith("//") and
                not re.search(r"(?:^|/)\.\.?(?:/|$)|[\\@;#?<>]", path), "url_path")
        safe_text(host+path)
        pairs = parse_qsl(parts.query, keep_blank_values=True, strict_parsing=True,
                          max_num_fields=5, errors="strict")
        keys = set()
        for k, v in pairs:
            require(k in ("page", "p", "q", "query", "search", "lang", "title", "id", "v",
                          "s", "year", "month", "start", "count", "format", "limit") and k not in keys
                    and re.fullmatch(r"[\w .,!:’'()+-]{1,90}", v), "url_parameters")
            keys.add(k)
            safe_text(v)
        clean = urlunsplit(("https", host, quote(path, safe="/-._~:()+,!'"), urlencode(pairs), ""))
        return text(public_data(clean), MAX_URL)
    except Rejected:
        raise
    except (UnicodeError, ValueError):
        raise Rejected("public_https") from None


def request(op, obj):
    one(op, ("search", "open"))
    if op == "search":
        query = fields(obj, ["query"])["query"]
        require(type(query) is str and 1<=len(query)<=MAX_QUERY_CHARS,
                f"search_query_1_to_{MAX_QUERY_CHARS}_characters")
        text(query,MAX_QUERY_CHARS)
        require(query.strip() == query and re.fullmatch(r"[\w .,+()'’!:-]+", query)
                and not SENSITIVE.search(query), "search_terms")
        normalized=safe_text(query)
        require(len(normalized)<=MAX_QUERY_CHARS,f"search_query_1_to_{MAX_QUERY_CHARS}_characters")
        return dict(op=op, query=normalized)
    fields(obj, ["url"], ["page"])
    return dict(op=op, url=address(obj["url"]), page=number(obj.get("page", 1), 1, 12, integer=True))


def validate(req):
    fields(req, ["op"], ["query", "url", "page"])
    require(req == request(req["op"], {k: v for k, v in req.items() if k != "op"}), "web_request")
    return req


def failure(code):
    return dict(status=one(code, ("denied", "unreachable", "unsupported", "timeout", "no_results",
                                  "page_unavailable", "http_error", "over_limit", "offline")),
                untrusted=True)


def result(data):
    """No headers, cookies, scripts, debug errors, credentials or unbounded values."""
    require(len(canonical(data).encode()) < MAX_RESPONSE-384, "web_size")
    fields(data, ["status", "untrusted"], ["url", "title", "text", "links", "page", "more", "truncated"])
    if data["status"] != "ok":
        require(data == failure(data["status"]) and data["untrusted"] is True, "web_failure")
        return data
    fields(data, ["status", "untrusted", "url", "title", "text", "links", "page", "more", "truncated"])
    require(data["untrusted"] is True and type(data["more"]) is bool
            and type(data["truncated"]) is bool and address(data["url"]) == data["url"], "web_result")
    number(data["page"], 1, 12, integer=True)
    text(data["title"], 180, empty=True)
    text(data["text"], PAGE, empty=True)
    require(type(data["links"]) is list and len(data["links"]) <= 8, "web_links")
    for link in data["links"]:
        fields(link, ["title", "url"])
        text(link["title"], 120)
        require(address(link["url"]) == link["url"], "web_link")
    return public_data(data)


def verify_event(store, b, kind):
    """Replay checks causal receipts. It never performs, schedules or retries a request."""
    from .store import value
    p, refs = b["payload"], b["causal_refs"]
    require(b["branch_id"] == b["identity_id"] and b["mode"] == "actual" and
            re.fullmatch("[a-f0-9]{64}", p["digest"]), "web_event")
    if kind == "web.requested":
        fields(p, ("operation", "index", "digest"))
        one(p["operation"], ("search", "open"))
        require(len(refs) == 2 and store.ref(refs[1])["kind"] == "shellm-run" and
                store.ref(refs[1])["branch"] == b["branch_id"], "web_origin")
        offer = store.adapter.original(store.db, refs[0])
        require(offer.get("kind") == "h01.library.offered", "web_offer")
        limit = offer["payload"].get("public_reads", 0)
        index = number(p["index"], integer=True)
        require(limit == UNLIMITED or index < limit, "web_budget")
        prior = value(store.db, "SELECT count(*) FROM events WHERE kind='web.requested' AND seq>?",
                      (store.ref(refs[0])["seq"],))
        require(prior == index+1, "web_budget")
    else:
        fields(p, ("status", "digest"))
        if p["status"] != "ok":
            failure(p["status"])
        require(len(refs) == 1 and store.adapter.original(store.db, refs[0]).get("kind") ==
                "h01.web.requested" and value(store.db,
                "SELECT count(*) FROM events WHERE kind='web.received' AND refs=?",
                (canonical(refs),)) == 1, "web_receipt")
