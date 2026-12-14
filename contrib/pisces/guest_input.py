"""Single-writer host gate for one proposed, frame-bound guest keypress."""

from hashlib import sha256
import secrets
import time

KEYS = frozenset(("up", "down", "left", "right", "esc", "ret", "spc", "tab"))


class GuestInput:
    def __init__(self, owner, send, capture, clock=time.monotonic):
        self.owner = owner
        self.clock = clock
        self.attach(send, capture)

    def attach(self, send, capture):
        # A reconnect, reset or replacement never inherits a previous session.
        self.revoke()
        self.send = send
        self.capture = capture
        self.session = secrets.token_hex(16)

    def revoke(self):
        self.actor = None
        self.keys = frozenset()
        self.pending = None
        self.deadline = 0.

    def grant(self, actor, keys, seconds):
        self.revoke()
        keys = frozenset(keys)
        if (not isinstance(actor, str) or not actor or not keys or not keys <= KEYS
                or type(seconds) is not int or not 1 <= seconds <= 60):
            raise ValueError("invalid input grant")
        self.actor, self.keys, self.deadline = actor, keys, self.clock() + seconds

    def describe(self, actor):
        authorized = self.actor is not None and actor == self.actor and self.clock() < self.deadline
        return dict(owner=self.owner, session=self.session,
                    keys=sorted(self.keys) if authorized else [])

    def propose(self, actor, key, frame):
        if key not in self.describe(actor)["keys"]:
            return None
        ticket = secrets.token_hex(16)
        self.pending = ticket, actor, key, sha256(frame).digest()
        return ticket

    def apply(self, actor, ticket):
        if not self.pending or self.pending[:2] != (ticket, actor):
            return "not_pending"
        pending = self.pending
        _, _, key, digest = pending
        if key not in self.describe(actor)["keys"]:
            self.revoke()
            return "expired"
        try:
            current = self.capture()
            current_digest = sha256(current).digest()
        except (OSError, RuntimeError, ValueError, TypeError):
            if self.pending is pending:
                self.revoke()
            return "capture_failed"
        if self.pending is not pending:
            return "superseded"
        self.pending = None
        if current_digest != digest:
            return "frame_changed"
        if key not in self.describe(actor)["keys"]:
            self.revoke()
            return "expired"
        # Consume before dispatch. An ambiguous transport failure must not trigger a retry.
        self.revoke()
        try:
            self.send(key)
        except (OSError, RuntimeError, ValueError):
            return "outcome_unknown"
        return "acknowledged"
