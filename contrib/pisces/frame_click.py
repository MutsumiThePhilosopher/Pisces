"""A trusted host can grant one left click within a rectangle on a particular view."""

from contextlib import contextmanager
from hashlib import sha256
import secrets
import time


def fingerprint(frame):
    width, height, pixels = frame
    if (type(width) is not int or type(height) is not int or min(width, height) <= 0
            or type(pixels) is not bytes or len(pixels) != width * height * 3):
        raise ValueError("expected tightly packed RGB pixels")
    return width, height, sha256(pixels).digest()


class FrameClick:
    """Single-writer, host-only gate. Submit every observed frame to observe()."""

    def __init__(self, capture, send, clock=time.monotonic):
        self.clock = clock
        self.attach(capture, send)

    def attach(self, capture, send):
        self.revoke()
        self.capture, self.send = capture, send

    @contextmanager
    def watch_page(self, page):
        """Invalidate a click on observed browser lifecycle boundaries."""
        def invalidate(*_):
            self.revoke()

        self.revoke()
        subscribed = []
        try:
            for event in ("framenavigated", "framedetached", "close", "crash"):
                page.on(event, invalidate)
                subscribed.append(event)
            yield self
        finally:
            self.revoke()
            for event in subscribed:
                page.remove_listener(event, invalidate)

    def revoke(self):
        self.grant_id = self.pending = self.actor = self.bounds = self.image = None
        self.deadline = 0

    def grant(self, actor, frame, bounds, seconds):
        self.revoke()
        width, height, digest = fingerprint(frame)
        left, top, right, bottom = bounds
        if (type(actor) is not str or not actor or type(seconds) is not int or not 1 <= seconds <= 60
                or any(type(n) is not int for n in (left, top, right, bottom))
                or not (0 <= left < right <= width and 0 <= top < bottom <= height)):
            raise ValueError("invalid click grant")
        self.image = (width, height, digest)
        self.actor, self.bounds = actor, (left, top, right, bottom)
        self.deadline = self.clock() + seconds
        self.grant_id = secrets.token_hex(16)
        return self.grant_id

    def observe(self, frame):
        if self.grant_id is None:
            return False
        try:
            valid = self.clock() < self.deadline and self.image == fingerprint(frame)
        except (TypeError, ValueError):
            valid = False
        if not valid:
            self.revoke()
        return valid

    def propose(self, actor, grant_id, x, y):
        if (self.grant_id is None or self.actor != actor or self.grant_id != grant_id
                or type(x) is not int or type(y) is not int or self.clock() >= self.deadline):
            return None
        left, top, right, bottom = self.bounds
        if not (left <= x < right and top <= y < bottom):
            return None
        ticket = secrets.token_hex(16)
        self.pending = ticket, x, y
        return ticket

    def apply(self, actor, ticket):
        pending = self.pending
        if not pending or pending[0] != ticket or self.actor != actor:
            return "not_pending"
        if self.clock() >= self.deadline:
            self.revoke()
            return "expired"
        grant = self.grant_id
        current = None
        try:
            current = fingerprint(self.capture())
        except (OSError, RuntimeError, TypeError, ValueError):
            return "capture_failed"
        finally:
            # Even a driver-specific exception invalidates every ticket
            # under this grant. Preserve a new grant issued by a callback.
            if current is None and self.grant_id == grant:
                self.revoke()
        if self.pending is not pending:
            return "superseded"
        expired = self.clock() >= self.deadline
        changed = current != self.image
        self.revoke()
        if expired or changed:
            return "expired" if expired else "frame_changed"
        try:
            self.send(pending[1], pending[2])
        except (OSError, RuntimeError, ValueError):
            return "outcome_unknown"
        return "acknowledged"
