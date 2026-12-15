"""AV01 on a dedicated X display and named PulseAudio monitor sources.

Use --bundle on the workstation for an ephemeral, stdlib-only script on
the device. The stream includes real losslessly compressed PCM. It must
go to the private AV relay through an encrypted channel, never to disk.
The dedicated display reports foreground X11 hints alongside its pixels.
No microphone, keystroke, clipboard or application API is used.
"""
import argparse
import base64
from collections import deque
from hashlib import sha256
import json
import os
import re
import select
import subprocess
import sys
import threading
import time
import zlib


if __package__:
    from .passive_source import Refresh,native,reduce_display,used,wide
    from .x_cursor import CursorPixels
    from .x_foreground import window_sensor,window_at,window_key


def bundle():
    from pathlib import Path
    here = Path(__file__).resolve()
    print(here.with_name("passive_source.py").read_text().split('if __name__==')[0])
    print(here.with_name("x_cursor.py").read_text())
    print(here.with_name("x_foreground.py").read_text())
    print(here.read_text())


def emit(message):
    # One locked BufferedWriter write, including the newline. The relay
    # can distinguish a severed connection from an observed silent tail.
    payload = json.dumps(message,separators=(",",":"),allow_nan=False).encode()
    if len(payload)>(9*1024*1024-65536 if message.get("canvas") else 523000):
        raise ValueError("observation exceeded transport limit")
    with output:
        sys.stdout.buffer.write(payload+b"\n")
        sys.stdout.buffer.flush()


def mute(device):
    try:
        answer = subprocess.check_output(["pactl","get-"+("source" if device.endswith(".monitor")
                                else "sink")+"-mute",device],stdin=subprocess.DEVNULL,timeout=2,
                                env=dict(os.environ,LC_ALL="C")).decode().strip().split()[-1]
        return {"yes":True,"no":False}.get(answer)
    except (OSError,subprocess.SubprocessError,IndexError,UnicodeError):
        return None


class Monitor(threading.Thread):
    """48 kHz stereo monitor tap. Device time below is an estimate from
    sample count and host reads. We do not have the DAC's precise clock.
    """
    def __init__(self,name,shutdown):
        super().__init__(daemon=True)
        self.device,self.done = name,shutdown
        self.epoch = 0
        self.status = None

    def settings(self):
        self.status = dict(monitor=mute(self.device),output=mute(self.device[:-8]),
                           checked=time.time())

    def read(self,pipe):
        segment = 0
        previous = None
        while not self.done.is_set():
            # Accumulate four 20 ms chunks. No VAD or energy gate on transport.
            chunks = []
            ticks = []
            for _ in range(4):
                if not select.select([pipe],[],[],2)[0]:
                    raise TimeoutError("no audio clock")
                block = pipe.read(3840)
                if len(block)!=3840:
                    raise EOFError("monitor disconnected")
                ticks.append(time.monotonic_ns())
                chunks.append(block)
            end = time.time_ns()
            data = b"".join(chunks)
            stalled = previous is not None and ticks[0]-previous>300_000_000
            emit(dict(lane="pcm",device=self.device,epoch=self.epoch,
                      first=segment,frames=3840,rate=48000,channels=2,format="s16le",
                      end_ns=end,ticks=ticks,muted=self.status,stalled=stalled,
                      pcm=base64.b64encode(zlib.compress(data,1)).decode()))
            segment += 3840
            previous = ticks[-1]

    def run(self):
        while not self.done.is_set():
            self.epoch += 1
            try:
                with subprocess.Popen(["parec","-d",self.device,"--raw","--rate=48000",
                      "--format=s16le","--channels=2","--latency-msec=40"],
                      stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,bufsize=3840) as proc:
                    try:
                        self.read(proc.stdout)
                    finally:
                        proc.terminate()
            except (EOFError,OSError,subprocess.SubprocessError) as err:
                emit(dict(lane="audio_gap",device=self.device,epoch=self.epoch,
                          reason=type(err).__name__,end_ns=time.time_ns()))
                self.done.wait(1.)


def residual(field,reference):
    """Lossless delta over a previously delivered keyframe. An unchanged
    scene still has a new capture time. Both endpoints verify the content.
    """
    if not reference or not field:
        return field
    if field["sha256"]==reference["sha256"]:
        return dict(sha256=field["sha256"],base=reference["sha256"],delta="")
    raw,old = [zlib.decompress(base64.b64decode(item["rgb"])) for item in (field,reference)]
    if len(raw)!=len(old):
        return field
    xor = int.from_bytes(raw,"little")^int.from_bytes(old,"little")
    delta = base64.b64encode(zlib.compress(xor.to_bytes(len(raw),"little"),1)).decode()
    if len(delta)+100>=len(field["rgb"]):
        return field
    return dict(sha256=field["sha256"],base=reference["sha256"],delta=delta)


def camera(seconds,period,wide_s,foreground=True):
    display = Refresh()
    overlay = CursorPixels(display.display)
    sensor = window_sensor(display,foreground)
    prior_window = None
    prior_cursor = None
    pointer_dirty = False
    start = previous = due = heartbeat = time.monotonic()
    frames = failures = sent = 0
    prior = overview = last = reference = None
    wide_next = wide_allowed = gap = 0.
    woken = polled = 0
    checks = []
    try:
        while True:
            now = time.monotonic()
            if now<due:
                if not display.ready():
                    select.select([display.fd],[],[],due-now)
                else:
                    time.sleep(due-now)
                continue
            due = max(due+period,now+period*.25)
            terminal = now>=start+seconds
            field = fine = canvas = sprite = position = None
            cursor_changed = False
            window = None
            try:
                react = display.ready()
                before = sensor.sample() if sensor else None
                raw = display.grab()
                sampled = time.monotonic()
                acquired = time.time()
                window = window_at(sensor,before,acquired)
                sprite = overlay.sample([display.w,display.h])
                if sprite and abs(sprite["sampled"]-acquired)>.25:
                    sprite = None
                if not sprite:
                    position = overlay.position([display.w,display.h])
                    if position and abs(position["sampled"]-acquired)>.25:
                        position = None
                key_cursor = ((sprite["point"],sprite["hot"],sprite["sha256"]) if sprite
                              else position and (position["point"],None,None))
                cursor_changed = key_cursor!=prior_cursor
                prior_cursor = key_cursor
                pointer_dirty |= cursor_changed
                gap = max(gap,sampled-previous)
                previous = sampled
                checks.append(round((sampled-start)*1e6))
                woken += int(react)
                polled += int(not react)
                comparable = prior is not None
                prior,fine = native(raw,prior)
                comparable = comparable and shape==prior[:2]
                shape = prior[:2]
                frames += 1
                if fine or not comparable:
                    overview = reduce_display(prior,overview if comparable else None,fine)
                    key = sha256(overview).hexdigest()
                    if key!=last:
                        field = base64.b64encode(zlib.compress(overview,2)).decode()
                        last = key
                if now>=wide_allowed and (now>=wide_next or pointer_dirty or fine and not fine["complete"]):
                    canvas = wide(prior,limit=None)
                    pointer_dirty = False
                    wide_next,wide_allowed = now+wide_s,now+2.
            except (ValueError,OSError):
                prior = last = None
                failures += 1
                if not frames:
                    if failures>5:
                        raise
                    continue
            changed = prior_window!=window_key(window)
            prior_window = window_key(window)
            if field or fine or canvas or cursor_changed or changed or not last or terminal or now>=heartbeat:
                current = time.monotonic()
                cpu,reaped = used()
                stamp = dict(format="x-root/v1",display=os.environ["DISPLAY"],
                             transform="root-pixels/1",scale=[1,1],overlay="root-without-X-cursor",
                             checks=checks,mono_ns=round(previous*1e9),frame=frames)
                if last:
                    stamp["pointer_version"] = "x11-pointer/2"
                    if position:
                        stamp["position"] = position
                if sensor and last:
                    stamp["foreground"] = window
                if sprite and last:
                    stamp["cursor"] = dict(point=sprite["point"],sampled=sprite["sampled"],
                                           sha256=sprite["sha256"])
                    if canvas:
                        stamp["layer"] = sprite
                row = dict(seq=sent,t=round(current-start,6),utc=time.time(),terminal=terminal,
                        frames=frames,timestamp=round(previous-start,6),failures=failures,
                        gap=round(gap,5),shape=shape,view=field,sha256=last,process=cpu,reaped=reaped,
                        native=fine,detail=True,field_kind="area/v1",period=period,
                        acquired=acquired,refresh=True,woken=woken,polled=polled,signals=display.signals,
                        camera=stamp)
                # Audio counters are merged at the receiving end, from the
                # actual samples that arrived there, never from elapsed time.
                if canvas:
                    row["canvas"] = residual(canvas,reference)
                    reference = canvas
                emit(row)
                sent += 1
                checks = []
                gap = 0.
                heartbeat = now+2.
            if terminal:
                break
    finally:
        display.close()


def observe_av(seconds,period,wide_s,devices,foreground=True):
    if (os.geteuid()==0 or not re.fullmatch(r":[0-9]{1,3}",os.getenv("DISPLAY",""))
            or not 1<=seconds<=43200 or not .08<=period<=2 or not 10<=wide_s<=600
            or len(devices)>3 or len(set(devices))!=len(devices)
            or any(not re.fullmatch(r"[a-zA-Z0-9_-][a-zA-Z0-9_.-]{0,59}\.monitor",d)
                   or d.startswith("-") or ".." in d for d in devices)):
        raise ValueError("invalid display or monitor")
    done = threading.Event()
    monitors = [Monitor(d,done) for d in devices]
    for m in monitors:
        m.settings()
        m.start()

    def refresh():
        while not done.wait(15):
            for m in monitors:
                m.settings()

    threading.Thread(target=refresh,daemon=True).start()
    try:
        camera(seconds,period,wide_s,foreground)
    finally:
        done.set()
        for m in monitors:
            m.join(3.)


output = threading.Lock()


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seconds",nargs="?",type=int,default=30)
    parser.add_argument("--bundle",action="store_true")
    parser.add_argument("--period",type=float,default=.1)
    parser.add_argument("--wide-s",type=int,default=30)
    parser.add_argument("--sink",action="append",default=[])
    parser.add_argument("--no-foreground",action="store_true",help="omit active title and focus observations")
    options = parser.parse_args()
    if options.bundle:
        bundle()
    else:
        observe_av(options.seconds,options.period,options.wide_s,options.sink,not options.no_foreground)
