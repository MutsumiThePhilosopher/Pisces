"""Private login view for a stock, unmodified Linux QQ client.

Only the QR image control of a *new* profile on a private X server can
be sampled. After a transition the operator may check the application chrome.
Never return pixels on stdout, inspect chat text, drive keys,
click buttons, present a recipient, accept a licence or authorize sending.
"""
from __future__ import annotations

import os
from pathlib import Path
import pwd
import re
import socket
import subprocess
import time

from . import desktop_status, qr
from .qr import check

USER = "ph01-qq"
PROFILE = Path("/var/lib/pisces-h01-qq")
DEPS = Path("/opt/pisces-h01/gateway/desktop-deps/usr/lib/x86_64-linux-gnu")
ZBAR = DEPS/"libzbar.so.0.3.0"
CLIENT = "/opt/QQ/qq"
WINDOW = 70
RUNTIME = "/run/h01-qq-"
UNIT = "ph01-qq-login.service"


def scan_area(tree, api, *, limit=180):
    """Recognize the official login widget, not a random code sent in a message.

    Use the private screen's accessibility tree. Only visit a login window.
    Skip chat lists, contact cards, status bars, text entries and dialogs.
    """
    pending = [tree]
    hint, found = False, []
    for _ in range(limit):
        if not pending:
            break
        item = pending.pop()
        role = item.get_role_name()
        if role in ("static","image"):
            label = item.get_name() or ""
            if role == "static":
                hint |= "扫码" in label and "登录" in label and "QQ" in label
            elif "二维码" in label:
                box = item.get_component_iface().get_extents(api.CoordType.SCREEN)
                found.append((item,(box.x,box.y,box.width,box.height)))
        if role in ("desktop frame","application","window","frame","document web","section",
                    "panel","embedded","filler","root pane","unknown","grouping"):
            count = item.get_child_count()
            if 0 < count <= 32:
                pending.extend(item.get_child_at_index(i) for i in range(count))
    if not hint or len(found)!=1:
        return None
    x,y,w,h = found[0][1]
    if not (120<=w<=300 and abs(w-h)<=2 and 0<=x<=1280-w and 0<=y<=900-h):
        return None
    return found[0]


def visible(marker, api):
    # Once displayed, interrogate only the original image handle. Never
    # enumerate the application's new window, contact list or chat contents.
    item,box=marker
    states=item.get_state_set()
    if states.contains(api.StateType.DEFUNCT) or not states.contains(api.StateType.SHOWING):
        return False
    b=item.get_component_iface().get_extents(api.CoordType.SCREEN)
    return (b.x,b.y,b.width,b.height)==box


def capture(gdk, box):
    root = gdk.get_default_root_window()
    check(root and (root.get_width(),root.get_height())==(1280,900),"display")
    x,y,w,h=box
    image=gdk.pixbuf_get_from_window(root,x,y,w,h)
    check(image is not None and (image.get_width(),image.get_height())==(w,h), "image")
    stride, channels = image.get_rowstride(), image.get_n_channels()
    check(channels in (3,4) and stride>=w*channels, "image_channels")
    data = bytes(image.get_pixels())
    red=b"".join(data[i*stride:i*stride+w*channels:channels] for i in range(h))
    return qr.sample(red,w,h,ZBAR)


def app(argv):
    return subprocess.Popen(argv,stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL,close_fds=True)


def worker(path, mode):
    import gi
    gi.require_version("Gdk","3.0")
    gi.require_version("Atspi","2.0")
    from gi.repository import Atspi, Gdk, GLib
    check(mode in ("probe","test-profile","show") and os.geteuid()==pwd.getpwnam(USER).pw_uid!=0, "user")
    check(re.fullmatch(r"/run/h01-qq-[a-zA-Z0-9_-]+/view",path), "console")
    home=Path(os.environ["HOME"])
    check(home.resolve()==home and home.is_dir() and home.stat().st_uid==os.geteuid()
          and not home.stat().st_mode & 0o077 and not any(home.iterdir()), "fresh_home")
    check((home.parent==Path("/tmp") if mode=="probe" else home.parent==PROFILE)
          and os.environ["DISPLAY"].startswith(":"), "private_display")
    os.chdir(home)
    rt=Path("/tmp/qq-runtime")
    rt.mkdir(mode=0o700)
    os.environ.update(XDG_RUNTIME_DIR=str(rt), DBUS_FATAL_WARNINGS="0", NO_AT_BRIDGE="0",
                      QT_ACCESSIBILITY="1", ACCESSIBILITY_ENABLED="1")
    with socket.socket(socket.AF_UNIX,socket.SOCK_SEQPACKET) as tty:
        tty.connect(path)
        # No worker has a capability to read from the operator's terminal.
        processes=[]
        try:
            processes.append(app(["/usr/libexec/at-spi-bus-launcher","--launch-immediately"]))
            time.sleep(.6)
            Atspi.init()
            time.sleep(.4)
            processes.append(app(["xfwm4","--compositor=off"]))
            client=app([CLIENT,"--force-renderer-accessibility=complete","--disable-gpu",
                        "--ozone-platform=x11"])
            processes.append(client)
            result=serve(tty,client,mode,Atspi,Gdk,GLib)
            if result=="transition" or (mode=="test-profile" and result=="scannable"):
                # The operator may now request a fixed, read-only status check.
                # No automatic messaging, account grant, login retry or relaunch.
                tty.close()
                desktop_status.serve_client(client, Atspi, GLib, os.environ["H01_QQ_UNIT"])
        finally:
            for proc in reversed(processes):
                if proc.poll() is None:
                    proc.terminate()


def serve(tty, client, mode, api, gdk, glib):
    """A QR disappearing is NOT an account assertion. Never link it to transport."""
    start=time.monotonic()
    shown=None
    missing=0
    known=False
    marker=None
    while client.poll() is None:
        now=time.monotonic()
        if shown is None and now-start>40:
            tty.send(b"no_widget" if not known else b"unreadable")
            return
        if shown is not None and now-shown>=WINDOW:
            tty.send(b"expired")
            return
        main=glib.MainContext.default()
        for _ in range(30):
            if not main.pending():
                break
            main.iteration(False)
        try:
            if shown is None:
                marker=scan_area(api.get_desktop(0),api)
            present=marker is not None and visible(marker,api)
        except Exception:
            # A defunct or inaccessible handle only indicates a transition.
            # It cannot establish a login, identity or permission to send.
            present=False
        if shown is None and present:
            box=marker[1]
            known=True
            try:
                image=capture(gdk, box)
            except qr.Unavailable:
                image=None
            if image is not None:
                qr.terminal(image,120,60)
                if mode in ("probe","test-profile"):
                    tty.send(b"scannable")
                    return "scannable"
                check(mode=="show","operation")
                frame=b"Q"+bytes([len(image)])+b"".join(image)
                check(tty.send(frame)==len(frame),"frame")
                del image,frame
                shown=time.monotonic()
        elif shown is not None and not present:
            missing+=1
            if missing>=3:
                tty.send(b"transition")
                return "transition"
        else:
            missing=0
        time.sleep(.35)
    tty.send(b"exited")
