"""Start a private, offline Xfce window manager and task list for pixel-only experiments."""

from contextlib import contextmanager, ExitStack
import json
import os
from pathlib import Path
import select
import socket
import subprocess as sp
import sys
import tempfile
import time

from audio_room import close

HERE = Path(__file__).resolve().parent
XML = """<?xml version="1.0" encoding="UTF-8"?>
<channel name="xfce4-panel" version="1.0">
  <property name="configver" type="int" value="2"/>
  <property name="panels" type="array">
    <value type="int" value="1"/>
    <property name="dark-mode" type="bool" value="{dark}"/>
    <property name="panel-1" type="empty">
      <property name="position" type="string" value="p={place};x=0;y=0"/>
      <property name="length" type="uint" value="100"/>
      <property name="position-locked" type="bool" value="true"/>
      <property name="icon-size" type="uint" value="20"/>
      <property name="size" type="uint" value="36"/>
      <property name="plugin-ids" type="array">
        <value type="int" value="1"/>
        <value type="int" value="2"/>
        <value type="int" value="3"/>
      </property>
    </property>
  </property>
  <property name="plugins" type="empty">
    <property name="plugin-1" type="string" value="tasklist">
      <property name="grouping" type="uint" value="0"/>
      <property name="show-labels" type="bool" value="true"/>
    </property>
    <property name="plugin-2" type="string" value="separator">
      <property name="expand" type="bool" value="true"/>
      <property name="style" type="uint" value="0"/>
    </property>
    <property name="plugin-3" type="string" value="clock"/>
  </property>
</channel>
"""


def launch(script, args, *, bottom=False, dark=True):
    if {name for _, name in socket.if_nameindex()} != {"lo"}:
        raise RuntimeError("test requires its own network namespace")
    with tempfile.TemporaryDirectory(prefix="ps-x-") as home:
        folder = Path(home)/".config/xfce4/xfconf/xfce-perchannel-xml"
        folder.mkdir(mode=0o700, parents=True)
        (folder/"xfce4-panel.xml").write_text(XML.format(dark=str(dark).lower(), place=10 if bottom else 6))
        env = dict(HOME=home, XDG_RUNTIME_DIR=home, TMPDIR=home, NO_AT_BRIDGE="1",
                   PATH=os.environ["PATH"], LANG="C.UTF-8", PISCES_TEST_DISPLAY="disposable",
                   OPENBLAS_NUM_THREADS="1", OMP_THREAD_LIMIT="1")
        sp.run(["xvfb-run", "-a", "-s", "-screen 0 880x540x24 -nolisten tcp",
                "dbus-run-session", "--", sys.executable, str(script), *args, "--child"], env=env, check=True)


def line(proc, expected):
    if not select.select([proc.stdout], [], [], 6)[0] or proc.stdout.readline().strip() != expected:
        raise RuntimeError("test client did not acknowledge "+expected)


def urgency(proc, client, value):
    proc.stdin.write(f"{client} {int(value)}\n")
    proc.stdin.flush()
    line(proc, "applied")


@contextmanager
def desktop(names, *, writing=False, seed=47081, lang="en"):
    if (os.environ.get("PISCES_TEST_DISPLAY") != "disposable" or
            not os.environ["XAUTHORITY"].startswith(os.environ["HOME"]+"/") or
            {name for _, name in socket.if_nameindex()} != {"lo"}):
        raise RuntimeError("test requires isolated Xvfb")
    with ExitStack() as stack:
        def spawn(command, **options):
            proc = sp.Popen(command, **options)
            stack.callback(close, proc)
            return proc
        wm = spawn(["xfwm4", "--compositor=off", "--sm-client-disable"])
        time.sleep(.6)
        panel = spawn(["xfce4-panel", "--disable-wm-check"])
        time.sleep(.7)
        apps = spawn(["/usr/bin/python3", HERE/"panel_apps.py", *names], stdin=sp.PIPE, stdout=sp.PIPE, text=True)
        line(apps, "ready")
        if writing:
            writer = spawn(["/usr/bin/python3", HERE/"notice_editor.py", str(seed), lang])
        time.sleep(1)
        if (wm.poll() is not None or panel.poll() is not None or apps.poll() is not None
                or (writing and writer.poll() is not None)):
            raise RuntimeError("test desktop incomplete")
        yield apps


def probe(dest):
    from PIL import ImageGrab
    import numpy as np
    dest.mkdir(mode=0o700)
    with desktop(("Inbox", "Calendar")) as apps:
        records = []
        def frame():
            return ImageGrab.grab(xdisplay=os.environ["DISPLAY"])
        base = frame()
        base.save(dest/"base.png")
        image = np.asarray(base).astype(np.int16)
        for i in (0, 1):
            urgency(apps, i, True)
            last = image
            for tick in range(21):
                time.sleep(.15)
                sample = frame()
                data = np.asarray(sample).astype(np.int16)
                mask = np.abs(data-image).max(axis=2)>24
                y, x = np.where(mask)
                bounds = [int(x.min()), int(y.min()), int(x.max()), int(y.max())] if len(x) else []
                records.append([i, tick, int(len(x)), bounds, int((np.abs(data-last).max(axis=2)>24).sum())])
                last = data
                if tick in (3, 10):
                    sample.save(dest/f"app-{i}-{tick}.png")
            urgency(apps, i, False)
            time.sleep(1)
        (dest/"probe.json").write_text(json.dumps(records))
        print(records, flush=True)


if __name__ == "__main__":
    if "--child" in sys.argv:
        probe(Path(sys.argv[1]))
    else:
        launch(Path(__file__).resolve(), sys.argv[1:])
