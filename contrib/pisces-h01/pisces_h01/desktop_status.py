"""Operator-only status of the viewer's private Linux desktop.

An accessibility indicator is weaker than an authenticated transport binding.
No text, commands, secrets, or images may cross this channel. No selector is
supplied by the caller and it is never available to a model.
"""
from __future__ import annotations

from collections import Counter, deque
import hashlib
import hmac
import os
from pathlib import Path
import re
import secrets
import socket
import stat
import struct
import time

from .qr import check

# Only window chrome, navigation controls and two dedicated profile fields
# are in scope. Do not query arbitrary accessible names or editable text.
CONTAINERS = frozenset(("application", "frame", "window", "root pane", "embedded",
                        "document web", "grouping", "section", "panel", "filler",
                        "tool bar", "navigation", "unknown", "dialog"))
NAV = (("toggle button", "消息"), ("toggle button", "联系人"), ("push button", "空间"))
LOGIN = (("image", "二维码"), ("push button", "登录"), ("push button", "其他登录方式"))
OFFLINE = ("重新登录", "重新连接", "账号已下线", "网络连接异常")
CONFIRM = ("请在手机上确认登录", "请在手机QQ上确认登录", "等待手机确认", "已扫码")
# Roles and classes are hints about visibility, never account credentials.
# A generic profile number is not evidence that it is the user's own ID.
LOGIN_FIELD = {"self-profile__header-uid", "account-info__qq", "account-info__uid"}
BUDDY_FIELD = {"buddy-profile__header-uid"}
OPAQUE = ("chat-msg", "chat-input", "msg-content", "message-content", "editor",
          "msg-list", "contact-list", "recent-contact", "recent-list", "message-list",
          "conversation-list", "message-bubble", "avatar-message", "preview", "qrcode-image",
          "history-message", "group-member", "forward-msg")
CONTROL = ("push button", "toggle button", "image", "alert")
PHASES = ("unverified_surface", "login_required", "mobile_confirmation", "signed_in_surface",
          "offline_notice", "client_exited", "transition")
EMPTY = b"\0"*32
HEADER = b"H01S1"
LIMIT = 1536


def socket_dir(unit):
    check(re.fullmatch(r"ph01-qq-(?:login|check-[a-f0-9]{12})\.service", unit), "unit")
    return Path("/run")/unit.removesuffix(".service")


def peer(conn):
    pid, uid, gid = struct.unpack("3i", conn.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12))
    check(pid > 1, "peer")
    return pid, uid, gid


def field(text):
    """Match only the entire QQ number indicator on an eligible profile."""
    m = re.fullmatch(r"(?:QQ(?:号|号码)?\s*[:：]?\s*)?([1-9][0-9]{4,11})", text.strip())
    return m[1] if m else None


def summary(controls, owner, buddy, complete):
    counts = Counter(controls)
    phase = "unverified_surface"
    if any((role, label) in counts for role in ("push button","alert","dialog") for label in OFFLINE):
        phase = "offline_notice"
    elif any(("static", label) in counts for label in CONFIRM):
        phase = "mobile_confirmation"
    elif any(pair in counts for pair in LOGIN):
        phase = "login_required"
    elif complete and all(counts[pair] == 1 for pair in NAV):
        phase = "signed_in_surface"
    if phase != "signed_in_surface":
        return phase, None, None
    own = field(owner[0]) if len(owner) == 1 else None
    other = field(buddy[0]) if len(buddy) == 1 and own is not None else None
    if own and own == other:
        other = None
    return phase, own, other


def walk(app, api):
    """Enumerate bounded, visible chrome on one pinned application only."""
    found, own, buddy = [], [], []
    queue = deque([app])
    marked = set()
    until = time.monotonic()+3
    complete = True
    for _ in range(LIMIT):
        if not queue:
            break
        if time.monotonic() > until:
            complete = False
            break
        item = queue.popleft()
        if item in marked:
            complete = False
            continue
        marked.add(item)
        role = item.get_role_name()
        if role not in CONTAINERS and role not in CONTROL and role != "static":
            continue
        if item is not app:
            states = item.get_state_set()
            if states.contains(api.StateType.DEFUNCT):
                complete = False
                continue
            if role in CONTROL or role == "static":
                if not states.contains(api.StateType.SHOWING):
                    continue
        attrs = item.get_attributes() or {}
        classes = set(attrs.get("class", "").split())
        if any(token in css.lower() for css in classes for token in OPAQUE):
            continue
        if role in CONTROL:
            # Cache only the small vocabulary of application indicators.
            word = (item.get_name() or "").strip()
            if (role, word) in NAV+LOGIN or word in OFFLINE:
                found.append((role, word))
        if role == "static":
            if classes & LOGIN_FIELD:
                own.append(item.get_name() or "")
            elif classes & BUDDY_FIELD:
                buddy.append(item.get_name() or "")
            elif any(s.startswith(("login-", "qrcode-", "qrcode__", "qr-login")) for s in classes):
                word = (item.get_name() or "").strip()
                if word in CONFIRM:
                    found.append((role, word))
        if role in CONTAINERS:
            children = item.get_child_count()
            if not 0 <= children <= 96 or children+len(marked)+len(queue) > LIMIT:
                complete = False
                continue
            queue.extend(item.get_child_at_index(i) for i in range(children))
    return summary(found, own, buddy, complete and not queue)


def observe(client, api):
    if client.poll() is not None:
        return "client_exited", None, None
    tree = api.get_desktop(0)
    n = tree.get_child_count()
    if not 1 <= n <= 24:
        return "unverified_surface", None, None
    apps = []
    for i in range(n):
        node = tree.get_child_at_index(i)
        if node.get_process_id() == client.pid:
            apps.append(node)
    if len(apps) != 1:
        return "unverified_surface", None, None
    point = walk(apps[0], api)
    if apps[0].get_process_id() != client.pid or client.poll() is not None:
        return "client_exited", None, None
    return point


def pump(glib):
    context = glib.MainContext.default()
    for _ in range(40):
        if not context.pending():
            break
        context.iteration(False)


def stable(client, api, glib):
    """Never infer success from disappearing controls or a single sample."""
    try:
        pump(glib)
        first = observe(client, api)
        time.sleep(.22)
        pump(glib)
        second = observe(client, api)
        if first == second:
            return first
        return "transition", None, None
    except Exception:
        return "unverified_surface", None, None


def tag(challenge, role, number):
    if number is None:
        return EMPTY
    return hmac.digest(challenge, (role+"\0"+number).encode("ascii"), hashlib.sha256)


def encode(sample, challenge):
    phase, owner, peer_number = sample
    return (HEADER + bytes([PHASES.index(phase)]) + tag(challenge, "owner", owner)
            + tag(challenge, "peer", peer_number))


def decode(data, challenge, policy):
    check(data.startswith(HEADER) and len(data) == len(HEADER)+65 and
          data[len(HEADER)] < len(PHASES), "status_frame")
    phase = PHASES[data[len(HEADER)]]
    check(phase == "signed_in_surface" or data[-64:] == EMPTY*2, "status_frame")

    def compare(value, role):
        if value == EMPTY:
            return "not_visible"
        if hmac.compare_digest(value, tag(challenge, role, policy[role])):
            return "matches"
        return "different"
    a = compare(data[-64:-32], "owner")
    b = compare(data[-32:], "peer") if a == "matches" else "not_checked"
    return dict(surface=phase, owner_indicator=a, peer_profile_indicator=b,
                account_verified=False, peer_verified=False, delivery=False)


def respond(conn, read_sample, operator_uid=0):
    """Fixed status query, not an RPC endpoint for desktop operations."""
    check(peer(conn)[1] == operator_uid, "operator_only")
    conn.settimeout(4)
    request = conn.recv(len(HEADER)+33)
    check(len(request) == len(HEADER)+32 and request.startswith(HEADER), "request")
    reply = encode(read_sample(), request[-32:])
    check(conn.send(reply) == len(reply), "reply")


def inquire(conn, policy):
    challenge = secrets.token_bytes(32)
    request = HEADER + challenge
    conn.settimeout(12)
    check(conn.send(request) == len(request), "query")
    return decode(conn.recv(128), challenge, policy)


def serve_client(client, api, glib, unit):
    """On-demand reads only, inside the existing manually started QQ process."""
    parent = socket_dir(unit)
    st = parent.lstat()
    check(parent.resolve() == parent and stat.S_ISDIR(st.st_mode) and st.st_uid == os.geteuid()
          and not st.st_mode & 0o077, "runtime_directory")
    address = parent/"status"
    with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as channel:
        channel.bind(str(address))
        os.chmod(address, 0o600)
        channel.listen(1)
        channel.settimeout(2)
        while client.poll() is None:
            try:
                conn, _ = channel.accept()
            except TimeoutError:
                continue
            with conn:
                try:
                    respond(conn, lambda:stable(client, api, glib))
                except Exception:
                    # An invalid request never changes the active login.
                    continue
