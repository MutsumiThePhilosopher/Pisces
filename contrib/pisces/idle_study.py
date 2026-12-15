"""Compare paired observations once per evidence revision on a quiet wake."""

import forecast_inquiry
import hashlib
import json
from math import comb
from pathlib import Path
import time

from self_cpu import reaped_ns

EVIDENCE = Path(__file__).with_name("evidence")


def local_reference(name):
    """A new machine may have no past observations. Don't invent substitutes."""
    try:
        raw = (EVIDENCE / name).read_text()
    except FileNotFoundError:
        return None
    return json.loads(raw)


def document_observations():
    reading = local_reference("attention-transfer.json")
    if reading is not None:
        yield "reading/history", [(r["document"], r["answer"] == r["expected"],
                                   r["without_history"] == r["expected"]) for r in reading["cases"]]
    previous = local_reference("document-exploration.json")
    if previous is None:
        return
    browsing = previous["evaluation"]
    for control in ("random", "shuffled"):
        pairs = []
        for rows in browsing.values():
            for active, reference in zip(rows["observed"], rows[control], strict=True):
                if active[0] != reference[0]:
                    raise ValueError("unpaired document")
                pairs.append((active[0], active[-1], reference[-1]))
        yield "navigation/" + control, pairs


def observations():
    yield from document_observations()
    follow = local_reference("ps15-sweep.json")
    if follow is None:
        return
    for age, group in follow.items():
        for regime in ("slower_past", "faster_past"):
            # Group counts are already paired. Expand only the discordances.
            row = group[regime]["change-aware"]["paired"]
            yield f"follow/{age}/{regime}", [
                (f"{label}-{n}", label == "improved", label == "regressed")
                for label, count in row.items() for n in range(count)]


def plan(records, studied):
    pending = []
    for topic, pairs in records:
        if any(type(a) is not bool or type(b) is not bool for _, a, b in pairs):
            raise ValueError("outcomes must be boolean")
        if len({key for key, _, _ in pairs}) != len(pairs):
            raise ValueError("duplicate paired observation")
        body = json.dumps([topic, sorted(pairs)], separators=(",", ":"))
        digest = hashlib.sha256(body.encode()).hexdigest()
        wins = sum(a and not b for _, a, b in pairs)
        losses = sum(b and not a for _, a, b in pairs)
        if digest not in studied and wins + losses:
            pending.append(dict(topic=topic, digest=digest, wins=wins, losses=losses,
                                priority=abs(wins-losses) / (wins+losses)**.5))
    return max(pending, key=lambda row: row["priority"], default=None)


def assess(candidate, comparisons=1):
    wins, losses = candidate["wins"], candidate["losses"]
    n = wins + losses
    tail = min(1., 2 * sum(comb(n, k) for k in range(min(wins, losses)+1)) / 2**n)
    tail = min(1., tail * comparisons)
    direction = "advantage" if wins > losses else "regression"
    return candidate | {"discordant": n, "adjusted_tail": tail,
                        "finding": direction if tail < .05 else "unresolved",
                        "next": "replicate_on_new_data" if tail < .05 else "collect_more_pairs"}


def replicate(topic, start=91000):
    from concern_shift import sample, perturb, score

    _, age, regime = topic.split("/")
    pairs = []
    for seed in range(start, start + 128):
        frame, history, target = sample(seed)
        events = list(perturb(history, regime, int(age)))
        pairs.append((seed, *(score(frame, events, target, arm) in ("hit", "quiet")
                               for arm in ("change-aware", "adaptive"))))
    candidate = plan([(topic, pairs)], set())
    return dict(first_seed=start, trials=len(pairs), candidate_hits=sum(a for _, a, _ in pairs),
                baseline_hits=sum(b for _, _, b in pairs),
                contrast=assess(candidate) if candidate else None)


def settle_research(ledger,candidate,now):
    """Account for one request. Study and receipt share the caller's DB transaction."""
    if candidate["action"]!="research":
        raise ValueError("a resting receipt cannot authorize research")
    cpu,wall,other = time.process_time_ns(),time.monotonic_ns(),reaped_ns()
    result = measure(ledger,now,candidate["id"])
    reason = result if result in ("idle_interrupted","study_paused","already_reviewed") else None
    return ledger.record_receipt(candidate,now,error=reason,study_result=result,
                                 study_cpu_ns=time.process_time_ns()-cpu,
                                 study_wall_ns=time.monotonic_ns()-wall,
                                 study_reaped_ns=reaped_ns()-other)


def study_once(ledger,now,request):
    """Standalone comparison for offline replays. A receipt is never a new request."""
    if request.get("action")!="research" or request.get("status")!="proposed":
        return
    with ledger.db:
        return measure(ledger,now,request["candidate"])


def measure(ledger, now, trigger_id):
    if ledger.snapshot("timer", now)["condition"] != "no_appointment":
        return "idle_interrupted"
    resource = ledger.resource(now)
    if resource and resource["cpu_busy_pct"] >= 80:
        return "idle_interrupted"
    rows = ledger.db.execute("""SELECT json_extract(body,'$.digest'),json_extract(body,'$.trigger')
                                FROM audit WHERE kind IN ('study','study_followup','forecast_inquiry')""")
    studied = set()
    for digest, trigger in rows:
        if trigger == trigger_id:
            return "already_reviewed"
        studied.add(digest)
    if ledger.study_reserve and ledger.study_reserve.poll(admission=True)["pause_study"]:
        return "study_paused"
    selected = forecast_inquiry.plan(ledger,now)
    if selected is not None:
        ledger.audit("forecast_inquiry",at=now,trigger=trigger_id,**selected)
        return "forecast_inquiry"
    try:
        records = list(observations())
        candidate = plan(records, studied)
    except (ValueError, OSError, TypeError, KeyError, IndexError):
        return "unavailable"
    if candidate:
        finding = assess(candidate, len(records))
        if candidate["topic"].startswith("follow/"):
            finding["replication"] = replicate(candidate["topic"])
            contrast = finding["replication"]["contrast"]
            finding["next"] = ("test_other_distributions" if contrast and
                               contrast["finding"] == finding["finding"] != "unresolved"
                               else "collect_more_pairs")
        ledger.audit("study", at=now, trigger=trigger_id, **finding)
        return "study"
    return extend_one(ledger, records, trigger_id, now) or "no_new_material"


def recent(ledger):
    rows = ledger.db.execute("SELECT body FROM audit WHERE kind='study' ORDER BY seq DESC LIMIT 16")
    return [json.loads(row[0]) for row in rows]


BATCHES = 4


def extensions(ledger):
    rows = ledger.db.execute("SELECT body FROM audit WHERE kind='study_followup' ORDER BY seq")
    return [json.loads(row[0]) for row in rows]


def extend_one(ledger, records, trigger, now):
    """Spend one wake on a new, disjoint batch. Do not test until all batches arrive."""
    current = {candidate["digest"] for record in records
               if (candidate := plan([record], set()))}
    previous = extensions(ledger)
    rows = ledger.db.execute("SELECT body FROM audit WHERE kind='study' ORDER BY seq")
    for row in rows:
        study = json.loads(row[0])
        digest = study["digest"]
        topic = study["topic"]
        if (digest not in current or not topic.startswith("follow/")
                or study["next"] != "collect_more_pairs"):
            continue
        history = [row for row in previous if row["digest"] == digest]
        if len(history) >= BATCHES:
            continue
        # Same fixed sample budget across topics. Never pool different topics.
        # Do not count a previously evaluated seed set as fresh on a revised topic.
        offset = sum(1 for r in previous if r["topic"] == topic)
        batch = replicate(topic, 120000 + 128 * offset)
        contrast = batch.pop("contrast") or {}
        entry = dict(batch, digest=digest, topic=topic, wins=contrast.get("wins", 0),
                     losses=contrast.get("losses", 0), batch=len(history)+1)
        if entry["batch"] == BATCHES:
            samples = history + [entry]
            counts = {name: sum(r[name] for r in samples)
                      for name in ("wins", "losses", "trials", "candidate_hits", "baseline_hits")}
            conclusion = assess(counts, len(records))
            conclusion["next"] = ("different_evidence_needed" if conclusion["finding"] == "unresolved"
                                  else "test_other_distributions")
            entry["conclusion"] = conclusion
        ledger.audit("study_followup", at=now, trigger=trigger, **entry)
        return "study_followup"


def progress(ledger):
    latest = {}
    for row in extensions(ledger):
        latest[row["topic"]] = row
    return list(latest.values())[-16:]
