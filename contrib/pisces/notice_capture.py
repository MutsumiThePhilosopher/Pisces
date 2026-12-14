"""Collect OS-rendered test alerts ONLY on a disposable offline Xvfb display."""
import argparse
from contextlib import contextmanager, ExitStack
from hashlib import sha256
import json
import os
from pathlib import Path
import random
import re
import socket
import subprocess as sp
import sys
import tempfile
import time
import zlib

import numpy as np
from PIL import ImageGrab


def schedule(seed, rounds):
    rng = random.Random(seed)
    jobs = ["single", "replace", "stack", "counter"] * (rounds // 4)
    rng.shuffle(jobs)
    t = 14.
    for i, kind in enumerate(jobs):
        subject = rng.choice(("Project", "Class", "Inbox", "Team"))
        body = rng.choice(("Is the file ready?", "I will be there in five minutes.",
                           "Have a look when you get back.", "Thanks!", "See you there."))
        start = "1 unread message" if kind == "counter" else body
        yield t, i, "start", subject, start
        if kind != "single":
            second = {"counter": "2 unread messages", "stack": "New event in ten minutes",
                      "replace": "One more thing..."}[kind]
            delay = rng.uniform(.82, 1.8)
            yield t+delay, i, kind, "Calendar" if kind == "stack" else subject, second
            if kind == "counter":
                yield t+delay+rng.uniform(.56, 1.2), i, kind, subject, "3 unread messages"
        t += rng.uniform(8., 10.)


def stimuli(seed, rounds, corpus):
    if corpus == "original":
        yield from schedule(seed, rounds)
        return
    rng = random.Random(seed+970)
    if corpus == "zh":
        titles = ("晨会", "项目讨论", "学习小组", "收件箱")
        bodies = ("下周一再确认时间。", "我已经到楼下了。", "你方便的时候看一下。",
                  "文件发到了邮箱，请查收。", "会议改到下午三点。", "笔记已经整理好了。")
        change, second = "补充一下，在二楼见。", ("日历", "十分钟后有会议")
        def count(n):
            return f"有{n}条未读消息"
    elif corpus == "en":
        titles = ("Notes", "Workshop", "Study group", "Planning")
        bodies = ("Can we meet next Monday?", "I am downstairs.", "Please check your email.",
                  "All the notes are ready.", "The meeting moved to three.", "Take a look when free.")
        change, second = "Meet on the second floor.", ("Schedule", "Meeting in ten minutes")
        def count(n):
            return f"{n} new item" + ("s" if n > 1 else "")
    else:
        raise ValueError("unknown corpus")
    jobs = list(schedule(seed, rounds))
    for i, (t, burst, kind, _, _) in enumerate(jobs):
        if kind == "start":
            name, content = rng.choice(titles), rng.choice(bodies)
            unread = 1
            if i+1 < len(jobs) and jobs[i+1][2] == "counter":
                content = count(unread)
        elif kind == "counter":
            unread += 1
            content = count(unread)
        elif kind == "replace":
            content = change
        else:
            name, content = second
        yield t, burst, kind, name, content


@contextmanager
def run_child(command):
    proc = sp.Popen(command)
    try:
        yield proc
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(2)
            except sp.TimeoutExpired:
                proc.kill()
                proc.wait()


def bounds():
    # Kept out of the learner. The referee also checks for visible pixel changes.
    raw = sp.check_output(["xwininfo", "-root", "-tree"], text=True, timeout=1)
    rects = []
    for row in raw.splitlines():
        if not re.search(r'"(?:xfce4-notifyd|dunst)"', row, re.I):
            continue
        match = re.search(r'(\d+)x(\d+)[+-]\d+[+-]\d+\s+([+-]\d+)([+-]\d+)', row)
        if match:
            w, h, x, y = map(int, match.groups())
            if min(w, h) >= 16:
                rects.append([x, y, w, h])
    return rects


def collect(args):
    out = args.out
    if (not os.environ.get("DBUS_SESSION_BUS_ADDRESS") or out.exists()
            or not os.environ.get("XAUTHORITY", "").startswith(os.environ["HOME"]+"/")
            or not re.fullmatch(r":[0-9]+", os.environ["DISPLAY"])):
        raise RuntimeError("expected a fresh private X display and output path")
    out.mkdir(mode=0o700)
    if args.server == "xfce":
        if args.bottom_left:
            sp.run(["xfconf-query", "-c", "xfce4-notifyd", "-p", "/notify-location",
                    "--create", "-t", "string", "-s", "bottom-left"], check=True)
        elif args.corner:
            # Original integer request was ignored by 0.9.7. Preserve that recording.
            sp.run(["xfconf-query", "-c", "xfce4-notifyd", "-p", "/notify-location",
                    "--create", "-t", "uint", "-s", str(args.corner)], check=True)
        command = [str(args.xfce)]
    else:
        command = ["dunst"]
    jobs = list(stimuli(args.seed, args.rounds, args.corpus))
    # Typical background movement: clock, terminal cursor, a process printing progress.
    workload = ("for i in $(seq 1 900); do printf 'Processing batch %3d / 900\\n' \"$i\"; "
                "if [ $((i%12)) -eq 0 ]; then sleep 5; else sleep .52; fi; done")
    if args.workload == "editor":
        activity = ["/usr/bin/python3", str(Path(__file__).with_name("notice_editor.py")),
                    str(args.seed+8127), args.corpus]
    else:
        activity = ["xfce4-terminal", "--disable-server", "--geometry=62x14+5+145",
                    "-x", "sh", "-c", workload]
    with ExitStack() as stack:
        services = [stack.enter_context(run_child(cmd)) for cmd in (
            command, ["xclock", "-digital", "-update", "1", "-geometry", "+205+6"], activity)]
        time.sleep(1.5)
        start = time.monotonic()
        due = 0.
        previous = 0
        events, frames = [], []
        until = jobs[-1][0]+13
        while (now := time.monotonic()-start) < until:
            if any(p.poll() is not None for p in services):
                raise RuntimeError("test desktop exited")
            if jobs and now >= jobs[0][0]:
                expected, index, kind, title, body = jobs.pop(0)
                replace = kind in ("replace", "counter")
                flags = ["-r", last] if replace else []
                last = sp.check_output(["notify-send", "-p", *flags, "-t", "3600",
                                        "-a", "Local trial", title, body], text=True, timeout=2).strip()
                events.append(dict(t=now, ack=time.monotonic()-start, scheduled=expected,
                                   burst=index, kind=kind, request=int(last)))
            if now >= due:
                image = np.asarray(ImageGrab.grab(xdisplay=os.environ["DISPLAY"]))
                stamp = time.monotonic()-start
                diff = np.bitwise_xor(image, previous)
                path = out / f"{len(frames):04}.z"
                data = zlib.compress(diff.tobytes(), 1)
                path.write_bytes(data)
                frames.append(dict(t=stamp, rects=bounds(), sha256=sha256(data).hexdigest()))
                previous = image
                due += args.period
            else:
                time.sleep(min(.02, due-now))
        doc = dict(server=args.server, seed=args.seed, shape=image.shape, period=args.period,
                   rounds=args.rounds, corner=args.corner, events=events, frames=frames)
        if args.workload != "terminal":
            doc["workload"] = args.workload
        if args.corpus != "original":
            doc["corpus"] = args.corpus
        if args.bottom_left:
            doc["placement"] = "bottom-left"
            positions = [box for frame in frames for box in frame["rects"]]
            if not any(x < image.shape[1]//2 and y > image.shape[0]//2 for x, y, _, _ in positions):
                raise RuntimeError("no confirmation of requested lower-left placement")
        (out/"trace.json").write_text(json.dumps(doc, sort_keys=True)+"\n")
        print(out.name, len(events), "requests", len(frames), "frames", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--rounds", type=int, choices=(4, 12, 20), default=12)
    parser.add_argument("--period", type=float, choices=(.35, .48), default=.35)
    parser.add_argument("--corpus", choices=("original", "en", "zh"), default="original")
    parser.add_argument("--workload", choices=("terminal", "editor"), default="terminal")
    parser.add_argument("--server", choices=("xfce", "dunst"), default="xfce")
    place = parser.add_mutually_exclusive_group()
    place.add_argument("--corner", type=int, choices=(0, 2), default=0)
    place.add_argument("--bottom-left", action="store_true")
    parser.add_argument("--xfce", type=Path,
                        default=Path("/usr/lib/x86_64-linux-gnu/xfce4/notifyd/xfce4-notifyd"))
    parser.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if {name for _, name in socket.if_nameindex()} != {"lo"}:
        raise RuntimeError("requires its own offline network namespace")
    if args.child:
        collect(args)
        return
    with tempfile.TemporaryDirectory() as home:
        # No inherited session, shared bus, audio sink or user profile.
        env = dict(HOME=home, XDG_RUNTIME_DIR=home, TMPDIR=home, NO_AT_BRIDGE="1",
                   PATH=os.environ["PATH"], LANG="C.UTF-8")
        # Support an extracted xfce4-notifyd as well as a system installation.
        if args.server == "xfce" and len(args.xfce.resolve().parents) >= 5:
            share = args.xfce.resolve().parents[4]/"share"
            env["XDG_DATA_DIRS"] = f"{share}:/usr/local/share:/usr/share"
        sp.run(["xvfb-run", "-a", "-s", "-screen 0 880x540x24 -nolisten tcp",
                "dbus-run-session", "--", sys.executable, __file__, *sys.argv[1:], "--child"],
               env=env, check=True)


if __name__ == "__main__":
    main()
