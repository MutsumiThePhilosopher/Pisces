"""Schedule one bounded local quiet-period review per new span of experience."""

import json
from time import time

from .headlong_cognition import _visible, apply, plan
from .storage import digest, encode


def _episodes(runtime):
    rows = runtime.db.execute(
        """SELECT body FROM inbox WHERE source='synthetic-workbench' AND position<=?
           AND json_extract(body,'$.kind')='observe' AND json_extract(body,'$.subject_ref') LIKE 'episode:%'
           ORDER BY position DESC LIMIT 8""", (runtime.cursor,),
    )
    episodes = []
    for row in rows:
        event = json.loads(row["body"])
        try:
            outcome = json.loads(event["value"])
        except ValueError:
            continue
        if (isinstance(outcome, dict) and isinstance(outcome.get("cue"), str)
                and outcome.get("result") in ("observed", "noise", "unavailable")):
            episodes.append((event["event_id"], event["subject_ref"], outcome["cue"], outcome["result"]))
    return episodes


def _pending(runtime):
    runtime.db.execute("CREATE TABLE IF NOT EXISTS headlong_quiet_done (span TEXT PRIMARY KEY)")
    visible, _ = _visible(runtime)
    if (visible["meeting"] or runtime.gaps() or runtime.control.status()["mode"] != "active"):
        return None, []
    episodes = _episodes(runtime)
    if not episodes:
        return None, []
    span = digest(encode(episodes))
    if runtime.db.execute("SELECT 1 FROM headlong_quiet_done WHERE span=?", (span,)).fetchone():
        return None, []
    return span, episodes


def arm(runtime, target):
    span, _ = _pending(runtime)
    if span is None:
        return None
    due = int(time()) + 4
    staged = target.with_suffix(".staged")
    staged.write_text(str(due), encoding="ascii")
    staged.replace(target)
    return due


def wake(runtime):
    span, episodes = _pending(runtime)
    if span is None:
        return {"action": "rest", "origin": "deterministic_rule", "quiet": {"reason": "no new eligible span"}}
    proposal = plan(runtime)
    observed = [episode for episode in episodes if episode[3] == "observed"]
    newest = episodes[0]
    peers = [row for row in observed if row[2] == newest[2] and row[1] != newest[1]]
    choice = "rest"
    reason = "no reliable new observation"
    if newest[3] == "observed" and proposal["public"]["load"] < 5:
        if peers and "associate" in proposal["actions"]:
            choice, reason = "associate", "distinct experiences share a cue"
        elif "review" in proposal["actions"]:
            choice, reason = "review", "one reliable experience"
    result = apply(runtime, proposal["plan_id"], choice, "deterministic_rule")
    runtime.db.execute("INSERT OR IGNORE INTO headlong_quiet_done VALUES (?)", (span,))
    return {**result, "quiet": {"span": span, "reason": reason, "evidence_ids": [row[0] for row in episodes],
                                "peer_evidence_ids": [row[0] for row in peers], "menu": sorted(proposal["actions"])}}
