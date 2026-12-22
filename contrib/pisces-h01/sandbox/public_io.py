"""Authenticated web receipts over the sealed block supervisor's existing command channel."""
from __future__ import annotations

import os
import re
import socket
import unicodedata
from urllib.parse import unquote_plus

from pisces_h01 import budget, experience, library, public_read as web
from pisces_h01.codec import Rejected, canonical, fields, hashed, parse, require
from pisces_h01.runtime import session
from pisces_h01.store import value


def fingerprint(s):
    return re.sub(r"[\W_]+", "", unicodedata.normalize("NFKC", s).casefold())


def guard_local(req, control, journal):
    """Local pre-reservation checks. No content is copied into receipts or errors."""
    from .public_excerpts import excerpts
    from pisces_h01.continuity.stage import content, MAX_TOTAL, COUNT
    import stat
    spans=excerpts(req)
    if not spans:
        return

    def check(raw):
        item=fingerprint(raw).encode()
        require(not any(span in item for span in spans), "private_excerpt")

    try:
        # The continuity inbox need not be projected back to classic H01 messages.
        for row in tuple(journal.items("inbox").values()):
            o=row.data["observation"]
            if o["source"]=="paired.dm":
                check(o.get("content") or "")
        check(library.checked(control.identity/"library/draft.md", library.MAX_DRAFT))
        count=total=0
        for folder in (control.work,control.identity/"memories"):
            stack=[folder]
            while stack:
                path=stack.pop()
                st=path.lstat()
                count+=1
                require(count<=COUNT+2 and not stat.S_ISLNK(st.st_mode),"private_tree")
                check(path.name)
                if stat.S_ISDIR(st.st_mode):
                    stack.extend(child for child in path.iterdir()
                                 if child!=control.identity/"memories"/".person-notes.lock")
                else:
                    require(stat.S_ISREG(st.st_mode),"private_tree")
                    raw=content(path)
                    total+=len(raw)
                    require(total<=MAX_TOTAL,"private_tree")
                    check(raw.decode("utf-8","replace"))
    except Rejected:
        raise
    except (OSError, ValueError, KeyError, TypeError, RuntimeError):
        raise Rejected("private_check_unavailable") from None


def guard_copy(req, c, runtime):
    """Reject direct quotations of private text. This is a conservative guard, not DLP."""
    if req["op"] == "search":
        terms = req["query"]
    else:
        terms = unquote_plus(req["url"].removeprefix("https://"))
    needle = fingerprint(terms)
    width = 7 if re.search("[一-龥]", terms) else 18
    if len(needle) < width:
        return
    # Overlapping phrases catch copy with a short prefix or suffix, including URL encoding.
    fragments = [needle[i:i+width] for i in range(0, len(needle)-width+1, max(1, width//2))]
    if req["op"] == "open":
        from .public_excerpts import abstract_number

        number = abstract_number(req["url"])
        if number is not None:
            fragments.append(number)

    def check(raw):
        source = fingerprint(raw)
        require(not any(f in source for f in fragments), "private_excerpt")
    check(library.checked(c.identity/"library/draft.md", library.MAX_DRAFT))
    for row in runtime.db.execute("SELECT id FROM steps WHERE kind='message' AND branch=? "
                                  "ORDER BY seq DESC LIMIT 128", (c.root,)):
        msg = runtime.store.adapter.original(runtime.db, row[0])
        check(msg.get("content", ""))


def call(c, run, row, enabled):
    require(enabled and c.identity.name == "pisces" and c.cfg["identity_scope"] == "single_user" and
            not c.cfg["external_delivery_enabled"] and web.KEY in os.environ, "no_web_grant")
    handles = [int(n) for n in os.environ[web.KEY].split(",")]
    require(1 <= len(handles) <= web.MAX_READS and len(set(handles)) == len(handles), "web_handles")
    request = web.validate(fields(row, ("type", "request"))["request"])
    cap = budget.snapshot(c.directory)
    require(cap and not cap["paused"] and not cap["expired"], "paused")
    with session(c, timeout=.5) as r:
        require(r.sync() and not experience.quarantined(r.db), "identity_quarantined")
        offer = r.db.execute("SELECT id,seq FROM events WHERE kind='library.offered' ORDER BY seq DESC LIMIT 1"
                             ).fetchone()
        require(offer and r.store.ref(run)["kind"] == "shellm-run" and
                r.store.ref(run)["branch"] == c.root and r.store.ref(run)["seq"] > offer["seq"], "web_run")
        meta = r.store.adapter.original(r.db, offer["id"])["payload"]
        index = value(r.db, "SELECT count(*) FROM events WHERE kind='web.requested' AND seq>?", (offer["seq"],))
        require(index < len(handles) == meta.get("public_reads", 0), "web_limit")
        guard_copy(request, c, r)
        reservation = r.record("web.requested", "operator",
                               dict(operation=request["op"], index=index, digest=hashed(request)),
                               [offer["id"], run])
    # The reservation survives failure. No projection lock during external I/O.
    packet = web.failure("unreachable")
    try:
        with socket.socket(fileno=os.dup(handles[index])) as conn:
            require(conn.type == socket.SOCK_SEQPACKET, "web_transport")
            conn.settimeout(8.0)
            conn.sendall(canonical(dict(index=index, request=request)).encode())
            packet = web.result(parse(conn.recv(web.MAX_RESPONSE+1), web.MAX_RESPONSE))
    except TimeoutError:
        packet = web.failure("timeout")
    except (OSError, Rejected):
        pass
    with session(c, timeout=.5) as r:
        event = r.record("web.received", "observer", dict(status=packet["status"], digest=hashed(packet)),
                         [reservation])
    return dict(id=event, web=packet, remaining=len(handles)-index-1)
