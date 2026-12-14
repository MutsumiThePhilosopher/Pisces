"""One-slot local arbitration for isolated calendar simulations and document study."""

import json

from cognition import decision_for
from idle_study import assess, document_observations, plan

POLICIES = ("user-only", "idle-only", "shared")


class CalendarRound:
    """Keep the offered target and its authority inside the participant process."""

    def __init__(self, ledger):
        self.ledger = ledger
        self.pending = None

    @staticmethod
    def basis(view):
        if "check" not in view["options"]:
            return None
        deps = view["dependencies"]
        return (view["epoch"], view["now"], view["target"]["id"],
                deps.get("grant:check"), deps.get("health"), deps.get("confirmation"))

    def offer(self, now):
        self.pending = None
        view = self.ledger.snapshot("timer", now)
        self.pending = self.basis(view)
        if self.pending is not None:
            return now - view["target"]["value"]["due"]
        return None

    def check(self, now, before_settle=None):
        pending, self.pending = self.pending, None
        if pending is None:
            return False
        view = self.ledger.snapshot("timer", now)
        if pending != self.basis(view):
            return False
        decision = decision_for(view, "script")
        if decision["action"] != "check":
            return False
        proposal = self.ledger.propose(view, decision, now)
        if before_settle:
            before_settle(self.ledger)
        return self.ledger.settle(proposal["id"], now)["status"] == "applied"


def turn(calendars, personal, now, policy="shared", *, before_settle=None):
    """One attempt per turn. Use separate, trusted, single-writer simulation ledgers."""
    if policy not in POLICIES:
        raise ValueError("unknown policy")
    stores = [*calendars, personal]
    paths = [store.db.execute("PRAGMA database_list").fetchone()[2] for store in stores]
    if len({id(s.db) for s in stores}) != len(stores) or len(set(filter(bool, paths))) != sum(map(bool, paths)):
        raise ValueError("each participant needs a separate ledger")
    if any(s.gateway or s.file_confirmations for s in stores):
        raise ValueError("simulation only")
    participants = [CalendarRound(db) for db in calendars]
    offers = {slot: age for slot, person in enumerate(participants) if (age := person.offer(now)) is not None}
    return allocate(personal, now, policy, len(calendars), offers,
                    lambda slot: participants[slot].check(now, before_settle))


def reserve_tick(db, now):
    """Commit the slot before dispatch. A lost reply cannot reopen it."""
    if type(now) is not int or not 0 < now < 2**63:
        raise ValueError("invalid allocation tick")
    if db.in_transaction:
        raise ValueError("allocation needs a separate commit")
    with db:
        db.execute("BEGIN IMMEDIATE")
        db.execute("""CREATE TABLE IF NOT EXISTS allocation_clock(
            singleton INTEGER PRIMARY KEY CHECK(singleton=1), through_tick INTEGER NOT NULL)""")
        if not db.execute("SELECT 1 FROM allocation_clock").fetchone():
            db.execute("""INSERT INTO allocation_clock
                SELECT 1, coalesce(max(json_extract(body,'$.at')), 0)
                FROM audit WHERE kind='allocation'""")
        changed = db.execute("UPDATE allocation_clock SET through_tick=? WHERE through_tick<?", (now, now))
        if not changed.rowcount:
            raise ValueError("allocation tick already consumed")


def allocate(personal, now, policy, count, offers, execute):
    """Only slot indices and overdue seconds enter the allocation rule."""
    if policy not in POLICIES or any(type(i) is not int or not 0 <= i < count
                                     or type(age) is not int or age < 0 for i, age in offers.items()):
        raise ValueError("invalid allocation input")
    reserve_tick(personal.db, now)
    history = [json.loads(row[0]) for row in personal.db.execute(
        "SELECT body FROM audit WHERE kind='allocation' ORDER BY seq DESC LIMIT 3")]
    last = next((row["slot"] for row in history if row["slot"] is not None), -1)
    selected = max(offers, key=lambda i: (offers[i], -((i-last-1) % count)), default=None)
    records = list(document_observations()) if policy != "user-only" else []
    done = {row[0] for row in personal.db.execute(
        "SELECT json_extract(body,'$.digest') FROM audit WHERE kind='document_study'")}
    interest = plan(records, done)
    # At most one study per four contested turns. A long overdue check takes precedence.
    eligible = (policy == "shared" and len(history) == 3
                and all(row["action"] == "check" for row in history)
                and max(offers.values(), default=0) < 60)
    finding = None
    if interest and (selected is None or eligible):
        selected = None
        finding = assess(interest, len(records))
        action, applied = "study", True
    elif selected is not None:
        action, applied = "check", execute(selected)
    else:
        action, applied = "rest", False
    result = dict(slot=selected, action=action, applied=applied, offers=len(offers),
                  study_available=bool(interest))
    with personal.db:
        if finding:
            personal.audit("document_study", at=now, **finding)
        personal.audit("allocation", at=now, **result)
    return result
