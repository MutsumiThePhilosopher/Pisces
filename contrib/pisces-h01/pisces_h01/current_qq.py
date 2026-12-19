"""Private operator adapter for the explicitly selected, already-running Linux QQ unit."""
from __future__ import annotations

import os
from pathlib import Path
import pwd
import re
import shlex
import time

from . import desktop_login as ui, desktop_status as ds, qq, qr
from .qr import check, Unavailable

ACCOUNT = "pisces"
ALLOWED = ds.CONTAINERS | {"landmark", "label", "push button", "paragraph"}
OPAQUE = ds.OPAQUE + ("password", "captcha")


def service():
    invocation = qq._property("InvocationID")
    pid = int(qq._property("MainPID"))
    p = Path("/proc") / str(pid)
    check(qq._property("ActiveState") == "active" and qq._property("User") == ACCOUNT
          and re.fullmatch("[a-f0-9]{32}", invocation) and pid > 1 and
          os.readlink(p/"exe") == ui.CLIENT and p.stat().st_uid == pwd.getpwnam(ACCOUNT).pw_uid != 0
          and "--force-renderer-accessibility" in qq._property("ExecStart")
          and ("/"+qq.SERVICE+"\n") in (p/"cgroup").read_text(), "desktop_unit")
    return pid, invocation


def environment():
    selected = {"DISPLAY", "DBUS_SESSION_BUS_ADDRESS", "XAUTHORITY", "XDG_RUNTIME_DIR", "AT_SPI_BUS_ADDRESS"}
    values = dict(PATH="/usr/bin:/bin", LANG="C.UTF-8",
                  GI_TYPELIB_PATH=str(ui.DEPS/"girepository-1.0"))
    for pair in shlex.split(qq._property("Environment")):
        k, _, v = pair.partition("=")
        if k in selected:
            check(k not in values and v and ";" not in v, "desktop_environment")
            values[k] = v
    check(re.fullmatch(r":[0-9]+(?:\.0)?", values["DISPLAY"]) and
          values["DBUS_SESSION_BUS_ADDRESS"].startswith(("unix:path=", "unix:abstract="))
          and values.get("AT_SPI_BUS_ADDRESS", "unix:").startswith("unix:"), "local_desktop")
    return values


def scan_grid(image):
    """The blue, antialiased official symbol needs contrast before geometry validation."""
    w, h = image.get_width(), image.get_height()
    stride, channels = image.get_rowstride(), image.get_n_channels()
    check(120 <= w == h <= 300 and channels in (3, 4) and stride >= w*channels, "image")
    data = bytes(image.get_pixels())
    green = b"".join(data[i*stride+1:i*stride+w*channels:channels] for i in range(h))
    for threshold in (235, 245, 250, 170):
        dark = bytes(0 if p < threshold else 255 for p in green)
        try:
            grid = qr.sample(dark, w, h, ui.ZBAR)
        except Unavailable:
            continue
        if grid:
            return grid
    raise Unavailable("unreadable_widget")


class Window:
    def __init__(self, rules):
        check(os.geteuid() == pwd.getpwnam(ACCOUNT).pw_uid != 0, "desktop_user")
        self.rules = qq.policy(rules)
        self.session = service()
        import gi
        gi.require_version("Atspi", "2.0")
        gi.require_version("Gdk", "3.0")
        from gi.repository import Atspi, Gdk, GLib
        self.A, self.G, self.loop = Atspi, Gdk, GLib
        Atspi.init()
        Atspi.set_timeout(1100, 3000)
        self.pump(.23)
        desktop = Atspi.get_desktop(0)
        own = [a for a in self.children(desktop, 24) if a.get_process_id() == self.session[0]]
        check(len(own) == 1, "desktop_application")
        self.app = own[0]

    def children(self, n, limit=64):
        count = n.get_child_count()
        check(0 <= count <= limit, "unexpected_controls")
        return [n.get_child_at_index(i) for i in range(count)]

    def pump(self, delay=0.0):
        end = time.monotonic()+delay
        while True:
            ds.pump(self.loop)
            if time.monotonic() >= end:
                return
            time.sleep(.035)

    def state(self, n, key):
        return n.get_state_set().contains(getattr(self.A.StateType, key))

    def visible(self, n):
        return self.state(n, "SHOWING") and not self.state(n, "DEFUNCT")

    def active(self):
        frames = [n for n in self.children(self.app) if self.visible(n) and self.state(n, "ACTIVE")]
        check(len(frames) == 1 and self.app.get_process_id() == self.session[0], "foreground")
        return frames[0]

    def rect(self, n):
        b = n.get_extents(self.A.CoordType.SCREEN)
        return b.x, b.y, b.width, b.height

    def walk(self, root, *, containers=ALLOWED, exclude=OPAQUE):
        queue, seen = [(root, ())], set()
        end = time.monotonic()+3
        while queue:
            n, path = queue.pop()
            check(len(seen) < 900 and n not in seen and len(path) < 128 and time.monotonic() < end,
                  "unexpected_tree")
            seen.add(n)
            role = n.get_role_name()
            if role == "password text":
                continue
            css = tuple((n.get_attributes() or {}).get("class", "").split())
            if any(t in c.lower() for c in css for t in exclude):
                continue
            yield n, role, css, path
            if role in containers:
                queue.extend((c, path+css) for c in reversed(self.children(n)))

    def action(self, n, name):
        check(self.visible(n) and self.state(n, "ENABLED") and 0 < n.get_n_actions() <= 8, "control")
        actions = [i for i in range(n.get_n_actions()) if self.A.Action.get_action_name(n, i) == name]
        check(len(actions) == 1 and self.session == service(), "action")
        check(self.A.Action.do_action(n, actions[0]), "rejected_control")

    def login(self):
        """No eligibility from a remembered number outside the original login form."""
        frame = self.active()
        seen, images, buttons, expired = [], [], [], False
        for n, role, css, path in self.walk(frame):
            if "login-container" not in path or not self.visible(n):
                continue
            if role == "entry" and "account-input" in path:
                seen.append(self.A.Text.get_text(n, 0, -1).strip() == self.rules["owner"])
            if "login-right" not in path or "qrcode-stage" not in path:
                continue
            if "expired" in css:
                expired = True
            if role == "push button" and "expired-btn" in css and n.get_name() == "刷新":
                buttons.append(n)
            if role == "image" and "qr-code-img" in css and n.get_name() == "二维码":
                images.append(n)
        check(seen == [True], "check_login_account_or_surface")
        check(len(images) == 1 and len(buttons) == int(expired), "login_widget")
        image = images[0]
        return image, self.rect(image), buttons

    def capture(self, refresh):
        n, box, buttons = self.login()
        if buttons and refresh:
            self.action(buttons[0], "press")
            self.pump(1.6)
            n, box, buttons = self.login()
        check(not buttons, "expired")
        x, y, w, h = box
        root = self.G.get_default_root_window()
        check(120 <= w == h <= 300 and 0 <= x <= root.get_width()-w
              and 0 <= y <= root.get_height()-h, "geometry")
        im = self.G.pixbuf_get_from_window(root, x, y, w, h)
        self.pump()
        check(im is not None and (im.get_width(), im.get_height()) == (w, h) and
              self.login() == (n, box, []) and service() == self.session, "surface_changed")
        return scan_grid(im), (n, box)

    def show(self, console):
        q, marker = self.capture(True)
        data = qr.terminal(q, *console())
        try:
            check(os.write(1, data) == len(data), "terminal")
            del data
            until = time.monotonic()+65
            while time.monotonic() < until:
                self.pump(.65)
                if not ui.visible(marker, self.A):
                    return "transition"
                try:
                    other, rect, refresh = self.login()
                    if refresh:
                        return "expired"
                    if (other, rect) != marker:
                        return "transition"
                    # Some releases keep the image control under a confirmation overlay.
                    if self.capture(False)[0] != q:
                        return "transition"
                except Unavailable:
                    return "transition"
            return "expired"
        finally:
            os.write(1, qr.RESTORE)
