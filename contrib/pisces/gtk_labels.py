"""Generate private, disposable GTK crops for an offline Chinese reading test."""
import argparse
from gettext import GNUTranslations
from hashlib import sha256
import json
import os
from pathlib import Path
import random
import re
import socket
import subprocess
import tempfile

ROOT = Path("/usr/share/locale/zh_CN/LC_MESSAGES")
DEVELOPMENT = ("xfce4-panel",)
EVALUATION = ("xfce4-terminal", "thunar", "mousepad")
STYLES = ("Sans Bold 8.25", "Sans 10", "Serif 10")


def terms(domain):
    with (ROOT/(domain+".mo")).open("rb") as stream:
        values = GNUTranslations(stream)._catalog.values()
        return {t for t in values if re.fullmatch(r"[\u4e00-\u9fff]{2,8}", t)}


def scenes(evaluation):
    known = set()
    for domain in DEVELOPMENT+EVALUATION:
        choices = sorted(terms(domain)-known)
        random.Random(f"local-labels-v1:{domain}").shuffle(choices)
        n = 64 if domain in DEVELOPMENT else 80
        if len(choices) < n:
            raise ValueError("translation pool changed")
        labels = choices[:n]
        known.update(labels)
        if evaluation == (domain in EVALUATION):
            for name in STYLES:
                for title in labels:
                    yield domain, name, title
        if not evaluation:
            break


def collect(root, evaluation):
    import gi
    gi.require_version("Gtk", "3.0")
    from gi.repository import Gtk, GLib
    rows = list(scenes(evaluation))
    random.Random(11873 if evaluation else 91607).shuffle(rows)
    data = []
    root.mkdir(mode=0o700)
    for base in range(0, len(rows), 32):
        page = rows[base:base+32]
        window = Gtk.OffscreenWindow()
        grid = Gtk.Grid()
        window.add(grid)
        labels = []
        for i, (_, style, title) in enumerate(page):
            widget = Gtk.Label()
            widget.set_markup(f'<span font_desc="{style}">{title}</span>')
            widget.set_size_request(208, 46)
            grid.attach(widget, i%4, i//4, 1, 1)
            labels.append(widget)
        window.show_all()
        loop = GLib.MainLoop()
        GLib.timeout_add(150, loop.quit)
        loop.run()
        screen = window.get_pixbuf()
        for i, (widget, (domain, style, title)) in enumerate(zip(labels, page)):
            a = widget.get_allocation()
            if (a.width, a.height) != (208, 46):
                raise ValueError("layout mismatch")
            sample = screen.new_subpixbuf(a.x, a.y, a.width, a.height)
            path = root/f"{base+i:04}.png"
            sample.savev(str(path), "png", [], [])
            data.append(dict(domain=domain, style=style, title=title,
                             digest=sha256(path.read_bytes()).hexdigest()))
        window.destroy()
    (root/"reference.json").write_text(json.dumps(data, ensure_ascii=False))
    print(len(data), "GTK crops", len({row["title"] for row in data}), "unique labels")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--evaluation", action="store_true")
    parser.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if {n for _, n in socket.if_nameindex()} != {"lo"}:
        raise RuntimeError("requires an offline network namespace")
    if args.child:
        collect(args.root, args.evaluation)
    else:
        with tempfile.TemporaryDirectory() as home:
            env = dict(PATH=os.environ["PATH"], HOME=home, XDG_RUNTIME_DIR=home, TMPDIR=home,
                       NO_AT_BRIDGE="1", LANG="C.UTF-8")
            subprocess.run(["xvfb-run", "-a", "-s", "-screen 0 1024x768x24 -nolisten tcp",
                            "/usr/bin/python3", __file__, args.root, "--child",
                            *(["--evaluation"] if args.evaluation else [])], check=True, env=env)
