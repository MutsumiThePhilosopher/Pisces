"""Operator-configured, read-visible-screen/key-only research desktop.

This is a local hardware adapter, not a security sandbox or a second scheduler.
Only trusted scripted tests use it in P0. Production use needs an isolated worker
and the native action/permission broker.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path
import copy
import os
import asyncio
import time
import uuid

import pexpect
import pyte

KEYS = {"ENTER": b"\r", "ESC": b"\x1b", "TAB": b"\t", "BACKSPACE": b"\x7f",
        "UP": b"\x1b[A", "DOWN": b"\x1b[B", "RIGHT": b"\x1b[C", "LEFT": b"\x1b[D",
        "PGUP": b"\x1b[5~", "PGDN": b"\x1b[6~", "HOME": b"\x1b[H", "END": b"\x1b[F"}
KEYS.update({f"CTRL+{c}": bytes([i + 1]) for i, c in enumerate("ABCDEFGHIJKLMNOPQRSTUVWXYZ")})


class Rejected(ValueError):
    pass


class Screen(pyte.Screen):
    """Use the upstream VT parser; add minimal application alternate buffer."""
    def __init__(self, columns, lines):
        self.primary = None
        super().__init__(columns, lines)

    def set_mode(self, *modes, **kwargs):
        if kwargs.get("private") and any(m in (47, 1047, 1049) for m in modes):
            if self.primary is None:
                self.primary = (copy.deepcopy(self.buffer), copy.deepcopy(self.cursor))
                self.erase_in_display(2)
                self.cursor_position()
            modes = tuple(m for m in modes if m not in (47, 1047, 1049))
        super().set_mode(*modes, **kwargs)

    def reset_mode(self, *modes, **kwargs):
        if kwargs.get("private") and any(m in (47, 1047, 1049) for m in modes):
            if self.primary is not None:
                self.buffer, self.cursor = self.primary
                self.primary = None
                self.dirty.update(range(self.lines))
            modes = tuple(m for m in modes if m not in (47, 1047, 1049))
        super().reset_mode(*modes, **kwargs)


@dataclass(frozen=True)
class Application:
    label: str
    argv: tuple[str, ...]


class Window:
    def __init__(self, app, root, columns, rows):
        self.id = uuid.uuid4().hex
        self.app = app.label
        self.screen = Screen(columns, rows)
        self.stream = pyte.ByteStream(self.screen)
        self.revision = 0
        self.exited = False
        self.error = None
        self.previous = None
        # No inherited service credentials or agent config. This is
        # process-level hygiene only, not network/filesystem containment.
        env = {"TERM": "xterm-256color", "LANG": "C.UTF-8", "LC_ALL": "C.UTF-8",
               "PATH": "/usr/local/bin:/usr/bin:/bin", "HOME": str(root),
               "TMPDIR": str(root), "SHELL": "/bin/bash", "PS1": "pisces$ "}
        self.child = pexpect.spawn(app.argv[0], list(app.argv[1:]), cwd=str(root),
                                   env=env, dimensions=(rows, columns), encoding=None,
                                   maxread=8192, timeout=0)
        self.child.delaybeforesend = 0

    def snapshot(self):
        c = self.screen.cursor
        return {"window": self.id, "app": self.app, "revision": self.revision,
                "rows": [line.rstrip() for line in self.screen.display],
                "cursor": {"row": c.y, "column": c.x, "visible": not c.hidden},
                "exited": self.exited, "error": self.error}

    def pump(self):
        # Bound work per timer tick; no single noisy app starves another.
        if not self.exited:
            for _ in range(8):
                try:
                    data = self.child.read_nonblocking(8192, timeout=0)
                    self.stream.feed(data)
                except pexpect.TIMEOUT:
                    break
                except pexpect.EOF:
                    self.exited = True
                    break
                except (OSError, ValueError) as e:
                    self.error = type(e).__name__
                    self.exited = True
                    break
        current = self.snapshot()
        signature = (current["rows"], current["cursor"], current["exited"], current["error"])
        if signature == self.previous:
            return None
        old = self.previous
        self.previous = signature
        self.revision += 1
        changed = [i for i, line in enumerate(current["rows"])
                   if old is None or line != old[0][i]]
        return {"revision": self.revision, "changed_rows": changed,
                "rows": {i: current["rows"][i] for i in changed},
                "cursor": current["cursor"], "exited": self.exited, "error": self.error}


class Desktop:
    def __init__(self, root: Path, applications: list[Application], *, columns=80,
                 rows=24, interval=.035, event_limit=128, max_windows=4):
        if not (40 <= columns <= 160 and 10 <= rows <= 60 and
                1 <= event_limit <= 1024 and 1 <= max_windows <= 8):
            raise ValueError("bounded_geometry")
        root = Path(root).resolve(strict=True)
        if not root.is_dir():
            raise ValueError("invalid_workdir")
        self.root = root
        self.apps = {a.label: a for a in applications}
        if len(self.apps) != len(applications):
            raise ValueError("duplicate_application")
        self.columns, self.rows = columns, rows
        self.windows = {}
        self.focus = None
        self.focus_epoch = 0
        self.generation = uuid.uuid4().hex  # stale actions never survive a restart
        self.events = deque(maxlen=event_limit)
        self.sequence = 0
        self.max_windows = max_windows
        self.closed = False
        self.interval = interval
        self.worker = asyncio.create_task(self._poll(), name="text-desktop-sensor")

    def _event(self, kind, **data):
        self.sequence += 1
        self.events.append({"generation": self.generation, "seq": self.sequence,
                            "kind": kind, "time_monotonic_ns": time.monotonic_ns(), **data})

    def _pump(self):
        for w in self.windows.values():
            delta = w.pump()
            if delta is not None:
                self._event("screen", window=w.id, **delta)

    async def _poll(self):
        while not self.closed:
            await asyncio.sleep(self.interval)
            self._pump()

    def _check_window_authority(self, generation, focus_epoch):
        # Trusted owner calls may omit both coordinates. Managed actions carry
        # their observed coordinates into this same synchronous worker turn.
        if generation is None and focus_epoch is None:
            return
        if self.closed or generation != self.generation:
            raise Rejected("stale_generation")
        if type(focus_epoch) is not int or focus_epoch != self.focus_epoch:
            raise Rejected("stale_focus")

    def open(self, name, *, generation=None, focus_epoch=None):
        self._check_window_authority(generation, focus_epoch)
        if self.closed or name not in self.apps or len(self.windows) >= self.max_windows:
            raise Rejected("application_or_window_limit")
        try:
            w = Window(self.apps[name], self.root, self.columns, self.rows)
        except (OSError, pexpect.ExceptionPexpect) as exc:
            self._event("open_error", app=name, error=type(exc).__name__)
            raise Rejected("application_open_failed") from exc
        self.windows[w.id] = w
        self.focus = w.id
        self.focus_epoch += 1
        self._event("open", window=w.id, app=name)
        self._event("focus", window=w.id)
        self._pump()
        return w.id

    def switch(self, window, *, generation=None, focus_epoch=None):
        self._check_window_authority(generation, focus_epoch)
        if self.closed or window not in self.windows:
            raise Rejected("unknown_window")
        self.focus = window
        self.focus_epoch += 1
        self._event("focus", window=window)

    def observe(self, since=None):
        self._pump()
        if since is not None and (type(since) is not int or since < 0 or since > self.sequence):
            raise Rejected("invalid_cursor")
        oldest = self.events[0]["seq"] if self.events else self.sequence + 1
        gap = since is not None and since < oldest - 1
        events = [] if since is None or gap else [e for e in self.events if e["seq"] > since]
        return {"generation": self.generation, "sequence": self.sequence,
                "gap": gap, "focus": self.focus, "focus_epoch": self.focus_epoch, "applications": list(self.apps),
                "windows": [{"window": w.id, "app": w.app, "revision": w.revision,
                             "exited": w.exited} for w in self.windows.values()],
                "screen": self.windows[self.focus].snapshot() if self.focus else None,
                "events": copy.deepcopy(events)}

    def input(self, *, generation, window, revision, focus_epoch, key=None, text=None):
        """Validate against the most recent observed screen and focus. No auto-repeat."""
        self._pump()
        if self.closed or generation != self.generation:
            raise Rejected("stale_generation")
        w = self.windows.get(window)
        if w is None or window != self.focus or w.exited or w.error:
            raise Rejected("unavailable_or_unfocused")
        if focus_epoch != self.focus_epoch:
            raise Rejected("stale_focus")
        if revision != w.revision:
            raise Rejected("stale_screen")
        if (key is None) == (text is None):
            raise Rejected("one_input")
        if text is not None:
            if not isinstance(text, str) or not text or len(text.encode("utf8")) > 2048 or not text.isprintable():
                raise Rejected("invalid_text")
            payload = text.encode("utf8")
        else:
            if not isinstance(key, str) or key not in KEYS:
                raise Rejected("unknown_key")
            payload = KEYS[key]
        # This is an acceptance for keyboard delivery, not proof of app effect.
        try:
            count = w.child.send(payload)
        except (OSError, pexpect.ExceptionPexpect):
            self._event("delivery", window=window, status="unknown")
            return {"status": "unknown"}
        status = "sent" if count == len(payload) else "unknown"
        self._event("delivery", window=window, status=status, bytes=count)
        return {"status": status, "bytes": count}

    def close_window(self, window, *, generation=None, focus_epoch=None):
        self._check_window_authority(generation, focus_epoch)
        if self.closed or window not in self.windows:
            raise Rejected("unknown_window")
        w = self.windows.pop(window)
        w.child.close(force=True)
        self._event("close", window=window)
        if self.focus == window:
            self.focus = next(reversed(self.windows), None)
            self.focus_epoch += 1
            self._event("focus", window=self.focus)

    async def close(self):
        if self.closed:
            return
        self.closed = True
        self.worker.cancel()
        try:
            await self.worker
        except asyncio.CancelledError:
            pass
        finally:
            for w in self.windows.values():
                w.child.close(force=True)
            self.windows.clear()
            self.focus = None

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_):
        await self.close()
