"""Operator-only single-peer QQ binding. Never drive the user's desktop or scrape conversations.

The StatusNotifierItem attests a process, not its login. A separate, authenticated
transport is needed for an actual message. No daemon, auto-forwarder or fallback to UI.
"""
from __future__ import annotations

import hashlib
import hmac
import http.client
import os
from pathlib import Path
import re
import shlex
import ssl
import subprocess
import sys
import uuid

from . import budget, experience
from .adapter import REPO
from .codec import (Fault, Rejected, canonical, fields, hashed, key, millis, name, number, one, parse,
                    public_data, require, text, uid)
from .config import Control, private, write_private
from .runtime import session
from .store import value

SERVICE = "pisces-qq.service"
PEER = re.compile("[1-9][0-9]{4,11}")
PIN = re.compile("[0-9a-f]{64}")
HELP = """headlong-h01-qq OP PRIVATE_DIR
Operator only. Inputs on stdin, never include identifiers or credentials on the command line.
pair and verify: {"label":"...","owner":"...","peer":"..."} (two distinct numeric IDs).
status and verify do not read messages. sample records desktop presence only.
provision: trusted private stdin with port, certificate, bearer, webhook, expires (UTC ms).
verify-transport: check the pinned login only. revoke: remove this operator's relay grant.
accept requires a signed private event. approve-reply requires a reply step ID and body SHA-256.
review-reply: {"reply":"UUID"} checks eligibility and prints the digest, never the text.
Both require an additional private, short-lived, operator-provisioned gateway. No background loop."""


def _property(k):
    return subprocess.check_output(
        ["/usr/bin/systemctl", "show", SERVICE, "--property="+k, "--value"],
        env={"PATH": "/usr/bin:/bin"}, text=True, timeout=4, stderr=subprocess.DEVNULL).strip()


def desktop():
    """Only the public tray status of a unique client in the pinned systemd cgroup."""
    try:
        import dbus
        invocation = _property("InvocationID")
        require(re.fullmatch("[a-f0-9]{32}", invocation) and _property("ActiveState") == "active",
                "inactive_desktop")
        main = Path("/proc") / str(int(_property("MainPID")))
        exe = "/opt/QQ/qq"
        require(os.readlink(main / "exe") == exe and main.stat().st_uid == os.geteuid(),
                "unexpected_client")
        group = (main / "cgroup").read_bytes()
        # A systemd-owned desktop may have its own session bus. Do not copy
        # its environment into any child, log, exception message or binding.
        addr = next((x.partition("=")[2] for x in shlex.split(_property("Environment"))
                     if x.startswith("DBUS_SESSION_BUS_ADDRESS=")), "")
        require(addr.startswith(("unix:path=", "unix:abstract=")) and ";" not in addr,
                "local_bus_required")
        b = dbus.bus.BusConnection(addr)
        bus = dbus.Interface(b.get_object("org.freedesktop.DBus", "/org/freedesktop/DBus",
                                        introspect=False), "org.freedesktop.DBus")
        tray = []
        for conn in b.list_names():
            if not conn.startswith(":"):
                continue
            try:
                pid = int(bus.GetConnectionUnixProcessID(conn, timeout=2))
                proc = Path("/proc") / str(pid)
                if (proc.stat().st_uid != os.geteuid() or os.readlink(proc / "exe") != exe
                        or (proc / "cgroup").read_bytes() != group):
                    continue
                props = dbus.Interface(b.get_object(conn, "/StatusNotifierItem", introspect=False),
                                       "org.freedesktop.DBus.Properties")
                status = str(props.Get("org.kde.StatusNotifierItem", "Status", timeout=2))
                tray.append((str(conn), pid, status))
            except (dbus.DBusException, OSError):
                continue
        require(len(tray) == 1 and _property("InvocationID") == invocation, "ambiguous_session")
        conn, pid, status = tray[0]
        one(status, ("Active", "NeedsAttention", "Passive"))
        pin = hashed([invocation, os.geteuid(), main.name, str(bus.GetId(timeout=2)), conn, pid])
        return pin
    except Rejected:
        raise
    except Exception:
        raise Fault("desktop_unavailable") from None


def policy(obj):
    fields(obj, ("peer", "owner", "label"))
    text(obj["label"], 64)
    require(isinstance(obj["peer"], str) and PEER.fullmatch(obj["peer"]), "one_numeric_peer")
    require(isinstance(obj["owner"], str) and PEER.fullmatch(obj["owner"])
            and obj["owner"] != obj["peer"], "distinct_login_id")
    return obj


def pair(directory, request):
    policy(request)
    require(directory.resolve() == directory and not directory.exists(), "binding_exists")
    pin = desktop()
    directory.mkdir(mode=0o700)
    write_private(directory / "pair.json", canonical(dict(**request, pin=pin, version=1)).encode())
    return status(directory)


def binding(d):
    require(d == d.resolve(strict=True), "binding_symlink")
    private(d, True)
    b = fields(parse(private(d / "pair.json").read_bytes()), ["label", "owner", "peer", "pin", "version"])
    policy(dict(peer=b["peer"], owner=b["owner"], label=b["label"]))
    require(type(b["version"]) is int and b["version"] == 1 and b["pin"] == desktop(),
            "client_changed")
    return b


def status(d, expected=None):
    b = binding(d)
    if expected is not None:
        require(all(b[k] == v for k, v in policy(expected).items()), "binding_mismatch")
    provisioned = (d / "relay.json").exists()
    return dict(pinned=True, private_only=True, peer_count=1, login_id_pinned=True, operator_label=True,
                verified_policy=expected is not None, desktop_present=True, account_verified=False,
                gateway_configured=provisioned, unattended_delivery=False)


def _qqnum(n):
    require(type(n) is int and PEER.fullmatch(str(n)), "numeric_id")
    return str(n)


def _plain(s):
    require(isinstance(s, str) and 1 <= len(s) <= 1500 and s.strip() and s == s.rstrip("\n")
            and all(c.isprintable() or c == "\n" for c in s)
            and "[cq:" not in s.lower(), "plain_text_only")
    return public_data(s)


PROFILE = ("port", "certificate", "bearer", "webhook", "expires")


def _validate(g, control, b):
    fields(g, ("owner", "root", "pin", *PROFILE))
    require(g["root"] == control.root and b["pin"] == g["pin"], "unbound_gateway")
    require(g["owner"] == b["owner"], "login_id")
    number(g["port"], 1024, 65535, integer=True)
    require(PIN.fullmatch(text(g["certificate"], 64)), "certificate_pin")
    for k in ("bearer", "webhook"):
        require(re.fullmatch("[A-Za-z0-9._~+/-]{24,256}", text(g[k], 256)), "credential_format")
    require(g["bearer"] != g["webhook"], "separate_credentials")
    require(0 < number(g["expires"], integer=True)-millis() <= 3600000, "expired_authorization")
    return g


def _credentials(path, control, b):
    return _validate(parse(private(path).read_bytes()), control, b)


def _login(g):
    require(_qqnum(_post(g, "get_login_info", {}).get("user_id")) == g["owner"], "wrong_login")


def transport(d, c, b, profile=None):
    """Provision or verify with a single read-only API call. Never enable sending."""
    require(c.cfg["identity_scope"] == "single_user", "single_user_only")
    path = d/"relay.json"
    if profile is not None:
        require(not path.exists() and not path.is_symlink(), "already_provisioned")
        g = _validate(dict(owner=b["owner"], root=c.root, pin=b["pin"],
                           **fields(profile, PROFILE)), c, b)
    else:
        g = _credentials(path, c, b)
    _login(g)
    require(binding(d) == b and g["expires"] > millis(), "client_changed")
    if profile is not None:
        write_private(path, canonical(g).encode())
    require(_credentials(path, c, b) == g, "revoked_gateway")
    return dict(account_verified=True, private_only=True, peer_count=1,
                expires=g["expires"], unattended_delivery=False)


def revoke(d):
    """The operator can withdraw a grant even after logout, expiry or a stopped controller."""
    require(d == d.resolve(strict=True), "binding_symlink")
    private(d, True)
    b = fields(parse(private(d/"pair.json").read_bytes()), ("label", "peer", "owner", "pin", "version"))
    path = d/"relay.json"
    if path.exists() or path.is_symlink():
        g = fields(parse(private(path).read_bytes()), ("owner", "root", "pin", *PROFILE))
        require(g["owner"] == b["owner"] and g["pin"] == b["pin"] and b["version"] == 1,
                "unbound_gateway")
        path.unlink()
    return dict(gateway_configured=False, unattended_delivery=False)


def _post(g, action, obj):
    """OneBot v11 via operator-owned TLS on loopback. Pin *before* writing the request."""
    one(action, ("get_login_info", "send_private_msg"))
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_2
    # The exact leaf DER is pinned out of band. Do not use the system trust
    # store, proxies, DNS, HTTP redirects or reusable pooled connections.
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    conn = http.client.HTTPSConnection("127.0.0.1", g["port"], timeout=3, context=ctx)
    try:
        conn.connect()
        cert = conn.sock.getpeercert(binary_form=True)
        require(cert and hmac.compare_digest(hashlib.sha256(cert).hexdigest(), g["certificate"]),
                "server_mismatch")
        conn.auto_open = False
        conn.request("POST", "/"+action, canonical(obj).encode(),
                     {"Authorization": "Bearer "+g["bearer"], "Content-Type": "application/json"})
        response = conn.getresponse()
        require(response.status == 200, "transport_status")
        packet = parse(response.read(16385))
        require(isinstance(packet, dict) and packet.get("status") == "ok"
                and type(packet.get("retcode")) is int and packet["retcode"] == 0
                and isinstance(packet.get("data"), dict), "gateway_response")
        return packet["data"]
    except (OSError, http.client.HTTPException):
        raise Fault("transport_failed") from None
    finally:
        conn.close()


def inbound(g, b, envelope):
    """Verify raw OneBot HMAC before parsing any names or content."""
    fields(envelope, ["signature", "body"])
    raw = envelope["body"]
    require(isinstance(raw, str) and isinstance(envelope["signature"], str), "signed_input")
    expected = "sha1=" + hmac.new(g["webhook"].encode(), raw.encode(), "sha1").hexdigest()
    require(hmac.compare_digest(expected.encode(), envelope["signature"].encode()), "bad_signature")
    e = parse(raw)
    require(isinstance(e, dict) and e.get("post_type") == "message"
            and e.get("message_type") == "private" and e.get("sub_type") == "friend"
            and not set(e).intersection(("group_id", "temp_source", "guild_id", "channel_id"))
            and _qqnum(e.get("self_id")) == g["owner"] == b["owner"]
            and _qqnum(e.get("user_id")) == b["peer"]
            and isinstance(e.get("sender"), dict)
            and _qqnum(e["sender"].get("user_id")) == b["peer"], "private_peer_only")
    require(-5000 <= millis()-1000*number(e.get("time"), integer=True) <= 60000, "stale")
    n = number(e.get("message_id"), -(2**31), 2**31-1, integer=True)
    segments = e.get("message")
    require(type(segments) is list and len(segments) == 1, "plain_text_only")
    segment = fields(segments[0], ["type", "data"])
    require(segment["type"] == "text", "plain_text_only")
    body = _plain(fields(segment["data"], ["text"])["text"])
    return n, body


def _address(c, g, b):
    # The actual account IDs and their dictionary-searchable hashes never
    # enter the trajectory. Stable only for this identity and peer pair.
    return "qq-" + hmac.new(c.secret, canonical([g["owner"], b["peer"]]).encode(),
                             "sha256").hexdigest()[:24]


def _gate(r, d, g, b, outgoing):
    c = Control(r.control.directory)
    require(c.root == r.control.root and c.hash == r.control.hash and c.cfg["h01_enabled"]
            and c.cfg["identity_scope"] == "single_user" and not experience.quarantined(r.db),
            "access_denied")
    require(binding(d) == b and _credentials(d / "relay.json", c, b) == g,
            "revoked_gateway")
    cap = budget.snapshot(c.directory)
    require(cap and not cap["paused"] and not cap["expired"], "inactive_budget")
    if not outgoing:
        require(cap["calls_remaining"] > 0, "inactive_budget")
    if outgoing:
        require(c.cfg["external_delivery_enabled"], "sending_disabled")
    _login(g)
    require(g["expires"] > millis() and _credentials(d/"relay.json", c, b) == g,
            "revoked_gateway")


def _reserve(r, topic, handle, instance, rate_ms, refs=()):
    require(not value(r.db, "SELECT observation FROM observed_instances WHERE instance=?",
                      (instance,)), "already_reserved")
    last = value(r.db, """SELECT max(occurred) FROM observations WHERE object=?
        AND json_extract(detail,'$.topic')=?""", (handle, topic))
    require(last is None or millis()-last >= rate_ms, "rate_limit")
    return r.signal(topic, handle, "reserved", refs, instance=instance)


def accept(r, d, g, b, obj):
    c = r.control
    n, body = inbound(g, b, obj)
    handle = _address(c, g, b)
    identity = name(c.identity.name)
    _gate(r, d, g, b, False)
    receipt = _reserve(r, "qq.in", handle, key("qq.in", handle, n), 1000)
    env = dict(PATH=f"{REPO}/bin:/usr/bin:/bin", LC_ALL="C.UTF-8",
               TRAJ_DIR=str(c.trajectories), TRAJ_ID=c.root, ROOT_TRAJ_ID=c.root,
               IDENTITY_DIR=str(c.identity), IDENTITY_NAME=identity,
               CHATRC=str(c.identity / "chat/.chatrc"), HOME=str(c.identity))
    try:
        p = subprocess.run([REPO / "bin/chat", "send", "--from", handle, "--to", identity,
                            "--key", "qq."+receipt], cwd=c.identity, env=env,
                           capture_output=True, timeout=12, input=body.encode())
    except subprocess.TimeoutExpired:
        raise Fault("check_native_chat") from None
    require(p.returncode == 0, "check_native_chat")
    r.drain()
    messages = [r.store.adapter.original(r.db, row[0]) for row in r.db.execute(
        """SELECT id FROM steps WHERE kind='message' AND branch=?
            AND seq > (SELECT seq FROM steps WHERE id=?) LIMIT 16""", (c.root, receipt))]
    matching = [m for m in messages if m.get("key") == "qq."+receipt and m.get("source") == "chat"
                and m.get("from") == handle and m.get("to") == identity and m.get("content") == body]
    require(len(matching) == 1, "ambiguous_message")
    step = matching[0]["step_id"]
    return dict(message=step, attestation=r.attest(step, "qq", handle))


def _reply(r, g, b, sid):
    uid(sid)
    c = r.control
    handle = _address(c, g, b)
    account = experience.account_id("qq", handle)
    identity = name(c.identity.name)
    require(value(r.db, "SELECT contact FROM accounts WHERE id=? AND visible", (account,)),
            "no_contact")
    original = r.store.adapter.original
    out = original(r.db, sid)
    require(value(r.db, "SELECT branch FROM steps WHERE id=?", (sid,)) == c.root
            and out["type"] == "message" and out.get("source") == "chat"
            and out.get("from") == identity and out.get("to") == handle
            and not set(out).intersection(("follow_up", "filename", "source_url", "key")),
            "reply_only")
    msg = uid(out.get("reply_to"))
    require(value(r.db, """SELECT 1 FROM messages WHERE step=? AND account=?
                            AND received BETWEEN ? AND ?""", (msg, account, millis()-300000, millis())),
            "no_recent_private_message")
    parent = original(r.db, msg)
    require(parent.get("to") == identity and parent.get("from") == handle
            and parent.get("key", "").startswith("qq."), "unknown_origin")
    nonce = uid(parent["key"][3:])
    require(value(r.db, """SELECT 1 FROM observations WHERE id=? AND object=?
                AND json_extract(detail,'$.topic')='qq.in'""", (nonce, handle)), "unknown_origin")
    body = _plain(out.get("content"))
    return msg, handle, body


def review(r, g, b, obj):
    sid = fields(obj, ("reply",))["reply"]
    msg, handle, body = _reply(r, g, b, sid)
    require(not value(r.db, "SELECT 1 FROM observed_instances WHERE instance=?",
                      (key("qq.out", msg),)), "already_reserved")
    return dict(reply=sid, sha256=hashlib.sha256(body.encode()).hexdigest())


def approve(r, d, g, b, obj):
    sid = fields(obj, ("reply", "sha256"))["reply"]
    msg, handle, body = _reply(r, g, b, sid)
    require(hashlib.sha256(body.encode()).hexdigest() == obj["sha256"], "review_mismatch")
    _gate(r, d, g, b, True)
    receipt = _reserve(r, "qq.out", handle, key("qq.out", msg), 30000, [msg, sid])
    # Reserve durably *before* the side effect. A crash or uncertain reply
    # consumes this permission. Neither replay nor a later send retries it.
    ok = False
    try:
        _gate(r, d, g, b, True)
        result = _post(g, "send_private_msg", dict(user_id=int(b["peer"]),
                       message=[dict(type="text", data=dict(text=body))], auto_escape=True))
        number(result.get("message_id"), -(2**31), 2**31-1, integer=True)
        ok = True
    finally:
        record = dict(type="delivery", source="qq-bridge", transport="qq", trigger_step=sid,
                      to=handle, status="delivered" if ok else "failed", step_id=str(uuid.uuid4()),
                      content="Private gateway accepted reply" if ok else "Unconfirmed. Do not retry.",
                      reservation=receipt)
        if not ok:
            record["reason"] = "unconfirmed"
        notice = r.store.adapter.publish(record)
    return dict(gateway_accepted=True, delivery=notice)


def main(args):
    if args in ([], ["--help"]):
        print(HELP)
        return
    require(len(args) == 2, "usage")
    op, d = args[0], Path(args[1]).absolute()
    one(op, ("pair", "status", "verify", "sample", "accept", "approve-reply",
             "review-reply", "provision", "verify-transport", "revoke"))
    if op == "revoke":
        return revoke(d)
    if op == "status":
        return status(d)
    if op in ("pair", "verify"):
        obj = parse(sys.stdin.buffer.read(16385))
        return pair(d, obj) if op == "pair" else status(d, obj)
    c = Control(os.environ["HEADLONG_H01_CONTROL"])
    require(not d.is_relative_to(c.identity) and not c.identity.is_relative_to(d), "binding_location")
    b = binding(d)
    if op == "provision":
        require(not sys.stdin.isatty(), "private_input_file_required")
        return transport(d, c, b, fields(parse(sys.stdin.buffer.read(16385)), PROFILE))
    if op == "verify-transport":
        return transport(d, c, b)
    if op == "sample":
        with session(c) as r:
            return dict(observation=r.signal("qq.desktop", "local-client", "present"))
    g = _credentials(d / "relay.json", c, b)
    obj = parse(sys.stdin.buffer.read(32769), 32768)
    with session(c) as r:
        r.drain()
        if op == "review-reply":
            return review(r, g, b, obj)
        return (accept if op == "accept" else approve)(r, d, g, b, obj)
