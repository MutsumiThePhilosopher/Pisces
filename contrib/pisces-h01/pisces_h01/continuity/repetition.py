"""Report equal, settled observations across autonomous wakes, without inferring intent."""
from __future__ import annotations

from typing import NamedTuple

from .activity import recent_actions
from .communication import CONVERSATION
from .journal import digest
from .scope import RETRACTIONS


class Observation(NamedTuple):
    kind: str
    target: tuple
    value: tuple
    parents: tuple = ()

    def compare(self, older):
        """Unrelated reads can interleave. Never bridge a known version change."""
        if self.kind != older.kind:
            return None
        if self.kind == "shelf_pages" and self.value[0] != older.value[0]:
            return False
        if self.target != older.target:
            if self.kind == "public_read" and set(self.target).intersection(older.target):
                return False
            return None
        return self.value == older.value


def observation(x, parents, public):
    """Only controller proofs may identify a source. Plain stdout identifies bytes alone."""
    effects = x.get("effects", ())
    if effects:
        from .public import read_outcomes

        if not public or any(e["operation"] != "web" for e in effects):
            return None
        outcomes = read_outcomes(x, parents)
        if len(outcomes) != len(effects) or set(outcomes.values()) != {"ok"}:
            return None
        return Observation("public_read", tuple(digest(e["intent"]) for e in effects),
                           tuple(e["read"]["value"] for e in effects), tuple(outcomes))
    if x["capability"] in ("memory_read", "world_query"):
        return Observation(x["capability"], (x["code"],), (x["result"],))
    if x["capability"] != "staged_local" or x.get("conversation_check"):
        return None
    note = x.get("activity", {})
    if type(note) is not dict:
        return None
    kind = note.get("kind")
    if kind == "shelf_pages":
        pages = tuple(note["pages"])
        ranges = tuple((a, b, digest(h)) for a, b, h in note.get("ranges", ()))
        if not (pages or ranges) or not all(type(p) is int and p > 0 for p in pages):
            return None
        if not all(type(a) is type(b) is int and 0 <= a < b for a, b, _ in ranges):
            return None
        return Observation(kind, (pages, tuple((a, b) for a, b, _ in ranges)),
                           (digest(note["draft"]), tuple(h for _, _, h in ranges)))
    if (kind in (None, "shelf_catalog", "history", "work_read")
            and x["sizes"]["stdout"] > 0 and x["sizes"]["truncated"] is False):
        target = (x["code"],) if kind in ("work_read", "history") else ()
        return Observation(kind or "stdout", target, (digest(x["observed_output"]),))
    return None


def wake_review(actions):
    """Describe the verified tail of one launch, even when every observation differs."""
    if len(actions) < 6:
        return None
    reads = 0
    last_write = None
    for step, x in enumerate(actions, 1):
        if (x.get("state") != "finished" or x.get("rc") != 0
                or any(x.get(k) for k in ("pending", "partial", "refusals", "denial", "timeout"))):
            reads = 0
            continue
        effects = x.get("effects", ())
        if x.get("published") and any(e.get("operation") == "publish" and e.get("receipt")
                                     for e in effects if isinstance(e, dict)):
            last_write = step
        if effects or any(x.get(k) for k in ("entries", "published", "explicit")):
            reads = 0
            continue
        try:
            # Use the same receipt evidence as equality checks, never the
            # command string, a keyword in stdout or a model's stated plan.
            digest(x["code"])
            digest(x["result"])
            if x.get("sizes", {}).get("truncated") or not observation(x, (), False):
                reads = 0
                continue
        except (KeyError, TypeError, ValueError, AttributeError):
            reads = 0
            continue
        reads += 1
    if reads >= 6:
        return dict(consecutive_observations=reads, last_confirmed_file_change_step=last_write,
                    scope="This wake only, steps start at 1. Different results may be useful. "
                          "What would one more check distinguish? You can use the evidence, "
                          "leave an uncertainty open or change direction. No need to write or send.")


def repeated(j, grant, inv, backend, *, public):
    """A bounded historical hint only. Stop at edits, ambiguous jobs and changed values."""
    if not (grant.paired_dm and j.grant == grant.id and inv.role == "monolith"
            and not j.get("followup", inv.thread) and j.control.identity.name == "pisces"
            and j.control.cfg["identity_scope"] == "single_user"):
        return None
    allowed = set(backend.domains)
    last, refs, domains, commands = None, [], set(), set()
    matches = 0
    with j._mutex:
        cutoff = max((j.events[r.ref]["seq"] for key in (CONVERSATION, RETRACTIONS)
                      if (r := j.get("dependency", key))), default=0)
        for row in recent_actions(j, grant):
            x = row.data
            event = j.events[row.ref]
            # Read under the snapshot lock without copying the entire unit and manifest.
            unit = j.records.get(("unit", x.get("request")))
            if not (event["kind"] == "action.terminal" and event["boot"] == j.boot
                    and (event["grant"], event["epoch"]) == (grant.id, j.epoch)
                    and event["seq"] > cutoff and set(row.domains) <= allowed
                    and unit and set(unit.domains) <= allowed):
                break
            u = unit.data
            if not (u.get("state") == "completed" and u.get("segment")
                    and type(u.get("manifest")) is dict and not u["manifest"].get("read_test")
                    and all(k in u and u[k] == x.get(k)
                            for k in ("request", "thread", "role", "revision", "grant", "epoch"))
                    and x.get("state") == "finished" and x.get("rc") == 0
                    and not any(x.get(k) for k in (
                        "pending", "partial", "published", "refusals", "entries", "denial", "timeout"))):
                break
            sizes = x.get("sizes", {})
            if type(sizes) is not dict or sizes.get("truncated"):
                break
            try:
                digest(x["code"])
                digest(x["result"])
                if x.get("explicit"):
                    # Pure handoff to the next wake is not a new tool observation.
                    if (x["explicit"]["kind"] == "final" and not x.get("effects")
                            and sizes.get("stdout") == 0):
                        continue
                    break
                item = observation(x, event["refs"], public and grant.web_reads)
            except (KeyError, TypeError, ValueError):
                # Optional evidence from a prior writer cannot abort a new request.
                break
            if not item:
                break
            if last is None:
                last = item
                current = u["segment"] == inv.segment
            else:
                equal = last.compare(item)
                if equal is None:
                    continue
                if not equal:
                    break
            matches += 1
            commands.add(x["code"])
            refs.extend((row.ref, *item.parents))
            domains.update(row.domains)
            domains.update(unit.domains)
    if matches >= 2:
        marker = dict(
            kind=last.kind, matches=matches, same_command=len(commands) == 1,
            last_check="this_wake" if current else "earlier_wake",
            scope="Equal past results among the last 32 actions. Equal stdout alone does not "
                  "identify the source. Current freshness, purpose and understanding are unknown.",
        )
        return marker, refs, sorted(domains)
    return None
