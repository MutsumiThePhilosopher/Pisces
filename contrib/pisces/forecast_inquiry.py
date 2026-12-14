"""Form a local shadow experiment from repeated prediction errors on idle wakes."""

import json
from collections import defaultdict

from prediction import FOUND, MISSING

WINDOW = 6


def history(ledger, limit=16):
    rows = ledger.db.execute("SELECT body FROM audit WHERE kind='forecast_inquiry' ORDER BY seq DESC LIMIT ?",
                             (limit,))
    return [json.loads(row[0]) for row in rows]


def observations(ledger, now):
    # Count each applied check at its first receipt position. Filtering before
    # LIMIT prevents a replay burst from evicting the discovery anchor.
    rows = ledger.db.execute("""
        SELECT a.seq, r.body, c.body FROM audit a
        JOIN receipts r ON r.id=json_extract(a.body,'$.candidate')
        JOIN candidates c ON c.id=r.id
        JOIN effects e ON e.candidate=r.id AND e.action='check'
        WHERE a.kind='receipt' AND e.subject=json_extract(c.body,'$.subject')
          AND e.observed=json_extract(r.body,'$.observed')
          AND NOT EXISTS (
              SELECT 1 FROM audit prior WHERE prior.kind='receipt'
                AND json_extract(prior.body,'$.candidate')=json_extract(a.body,'$.candidate')
                AND prior.seq<a.seq
          )
          AND json_extract(r.body,'$.status')='applied'
          AND json_extract(r.body,'$.at')<=?
        ORDER BY a.seq DESC LIMIT 128
    """, (now,))
    groups = defaultdict(list)
    for seq, body, candidate in reversed(rows.fetchall()):
        r, c = json.loads(body), json.loads(candidate)
        pred = c["prediction"]
        if pred["external"] not in (FOUND, MISSING) or r["observed"] not in (FOUND, MISSING):
            continue
        scope = (c["subject"], pred["source"], r.get("evidence", {}).get("source", "simulation"))
        groups[scope].append((seq, r["candidate"], pred["external"] == FOUND, r["observed"] == FOUND))
    return groups


def discover_cycle(rows):
    """Find the shortest exact period with two repeats beyond its first example."""
    values = [row[-1] for row in rows]
    if len(values) < 3 * WINDOW:
        return None
    for width in range(1, len(values)//3 + 1):
        if values[width:] != values[:-width]:
            continue
        # Simpler hypotheses already have a short-history test.
        if width <= 2:
            return None
        errors = sum(predicted != actual for _, _, predicted, actual in rows[width:])
        if errors < 3:
            return None
        return dict(method="cycle", cycle=values[-width:], original_errors=errors,
                    trial_errors=0, question=f"Will outcomes recur every {width} checks?")
    return None


def predict(previous, invert, cycle, index):
    return cycle[index % len(cycle)] if cycle else previous != invert


def compare(rows, previous, invert, cycle=None):
    baseline = alternative = 0
    for index, (_, _, predicted, actual) in enumerate(rows):
        baseline += predicted != actual
        trial_prediction = predict(previous, invert, cycle, index)
        alternative += trial_prediction != actual
        previous = actual
    return dict(original_errors=baseline, trial_errors=alternative)


def anchor(task):
    return task.get("anchor") or task["refs"][-1]


def testing_task(task):
    return task.get("state") == "waiting" or task.get("followup") is True


def predict_trial(ledger, candidate, now):
    """Commit the next shadow prediction before the confirmation source is read."""
    source = "file_confirmation" if ledger.file_confirmations is not None else "simulation"
    scope = (candidate["subject"], candidate["prediction"]["source"], source)
    task = next((row for row in history(ledger, -1) if tuple(row["scope"]) == scope), None)
    if not task or not testing_task(task) or not task.get("prospective"):
        return None
    rows = observations(ledger, now).get(scope, [])
    fresh = [row for row in rows if row[0] > task["cursor"]]
    if len(fresh) >= WINDOW or anchor(task) not in {row[1] for row in rows}:
        return None
    verified = verify_chain(ledger, task, fresh)
    return verified["next"] if verified else None


def forecast(task, support, previous, correct, count):
    confidence = (2 + correct)/(3 + count)
    found = predict(previous, task["method"] == "alternate", task.get("cycle"), count)
    return dict(origin=task["trigger"], support=support, found=found,
                p_found=confidence if found else 1-confidence, prior_trials=count)


def effect_boundary(ledger, subject):
    # Store an identity, not a physical row number, across reopen or VACUUM.
    return ledger.db.execute("""SELECT candidate FROM effects WHERE subject=? AND action='check'
                                ORDER BY rowid DESC LIMIT 1""", (subject,)).fetchone()[0]


def contiguous(ledger, task, keys):
    """Compare visible receipts to the first actual checks after this question."""
    subject, predictor, source = task["scope"]
    boundary = task.get("effect_boundary", anchor(task))
    row = ledger.db.execute("SELECT rowid FROM effects WHERE candidate=?", (boundary,)).fetchone()
    if row is None:
        return False
    # Do not read outcome values here. A missing receipt has unknown source
    # and cannot justify skipping the check. Rejected proposals have no effect.
    rows = ledger.db.execute("""
        SELECT e.candidate FROM effects e
        LEFT JOIN candidates c ON c.id=e.candidate
        LEFT JOIN receipts r ON r.id=e.candidate
        WHERE e.rowid>? AND e.subject=? AND e.action='check'
          AND (c.id IS NULL OR r.id IS NULL OR (
              json_extract(c.body,'$.prediction.source')=?
              AND coalesce(json_extract(r.body,'$.evidence.source'),'simulation')=?))
        ORDER BY e.rowid LIMIT ?
    """, (row[0], subject, predictor, source, WINDOW))
    return [item[0] for item in rows] == keys


def verify_chain(ledger, task, batch):
    """Reconstruct every pre-outcome probability before trusting a score or learning."""
    support, previous, cursor = anchor(task), task["previous"], task["cursor"]
    correct, losses, baseline, surprises = 0, [], [], []
    keys = [key for _, key, _, _ in batch]
    if not contiguous(ledger, task, keys):
        return None
    records = defaultdict(list)
    if keys:
        rows = ledger.db.execute("""
            SELECT a.seq, a.kind, a.body, c.id, c.body, r.body
            FROM audit a JOIN candidates c ON c.id=CASE a.kind
                WHEN 'prediction' THEN json_extract(a.body,'$.id')
                WHEN 'receipt' THEN json_extract(a.body,'$.candidate') END
            JOIN receipts r ON r.id=c.id
            WHERE a.kind IN ('prediction','receipt')
              AND c.id IN (SELECT value FROM json_each(?))
            ORDER BY a.seq
        """, (json.dumps(keys),))
        for seq, kind, body, key, candidate, receipt in rows:
            if body != (candidate if kind == "prediction" else receipt):
                return None
            records[key].append((seq, kind, json.loads(body)))
    for count, (seq, key, _, actual) in enumerate(batch):
        if len(records[key]) != 2:
            return None
        (start, kind, candidate), (end, result, receipt) = records[key]
        if kind != "prediction" or result != "receipt" or not cursor < start < end == seq:
            return None
        expected = forecast(task, support, previous, correct, count)
        if json.dumps(candidate.get("trial"), sort_keys=True) != json.dumps(expected, sort_keys=True):
            return None
        p = expected["p_found"]
        loss = (p-actual)**2
        original = candidate["prediction"].get("p_found")
        if type(original) not in (float,int) or not 0 <= original <= 1:
            return None
        base = (original-actual)**2
        if receipt.get("trial_brier") != loss or receipt.get("forecast_brier") != base:
            return None
        losses.append(loss)
        baseline.append(base)
        if abs(p-actual) >= .75:
            surprises.append(count+1)
        correct += expected["found"] == actual
        previous, support, cursor = actual, key, end
    return dict(next=forecast(task, support, previous, correct, len(batch)),
                trial_brier=sum(losses)/len(batch) if batch else None,
                baseline_brier=sum(baseline)/len(batch) if batch else None, surprises=surprises)


def plan(ledger, now):
    latest = {}
    for item in history(ledger, -1):
        latest.setdefault(tuple(item["scope"]), item)
    pending = []
    for scope, rows in observations(ledger, now).items():
        last = latest.get(scope, {})
        fresh = [r for r in rows if r[0] > last.get("cursor", 0)]
        testing = testing_task(last)
        if testing and anchor(last) not in {r[1] for r in rows}:
            # The discovery boundary fell outside the bounded view. Do not silently
            # substitute a later block for the first six prospective observations.
            entry = dict(scope=scope, refs=[], cursor=rows[-1][0], state="lost_context",
                         method=last["method"], origin=last["trigger"])
            pending.append(((True, 0, -rows[-1][0]), entry))
            continue
        if len(fresh) < WINDOW:
            continue
        batch = fresh[:WINDOW] if testing else fresh[-WINDOW:]
        entry = dict(scope=scope, refs=[r[1] for r in batch], cursor=batch[-1][0])
        cycle = discover_cycle(rows) if ledger.idle_choice and not testing else None
        if cycle:
            gain = cycle["original_errors"]
            entry.update(cycle, refs=[row[1] for row in rows], state="waiting", prospective=True,
                         previous=fresh[-1][-1], cursor=ledger.db.execute("SELECT max(seq) FROM audit").fetchone()[0])
        elif testing:
            score = compare(batch, last["previous"], last["method"] == "alternate", last.get("cycle"))
            gain = score["original_errors"] - score["trial_errors"]
            state = "replicate" if gain >= 2 else "abandon" if gain < 0 else "inconclusive"
            if last.get("prospective"):
                verified = verify_chain(ledger, last, batch)
                if verified is None:
                    state = "unverified"
                    score = {}
                    gain = 0
                    entry["trial_brier"] = None
                else:
                    entry.update({k:v for k,v in verified.items() if k != "next"})
                entry.update(prospective=True, question=last["question"])
                if last.get("followup"):
                    # A second block ends this question even when still inconclusive.
                    entry["discovery"] = last["origin"]
                    entry["first_result"] = last["state"]
                    if state == "replicate":
                        state = "replicated" if last["state"] == "replicate" else "promising"
                elif ledger.idle_choice and state in ("replicate", "inconclusive"):
                    # The first result may be reviewed late. Freeze a fresh boundary
                    # at that review and never score intervening checks as new trials.
                    if last.get("cycle"):
                        pattern = last["cycle"]
                        offset = len(fresh) % len(pattern)
                        entry["cycle"] = pattern[offset:] + pattern[:offset]
                    entry.update(followup=True, previous=rows[-1][-1], anchor=rows[-1][1],
                                 skipped=len(fresh)-WINDOW,
                                 cursor=ledger.db.execute("SELECT max(seq) FROM audit").fetchone()[0])
            entry.update(score, state=state, method=last["method"], origin=last["trigger"])
        else:
            candidates = [compare(batch[1:], batch[0][-1], invert) for invert in (False, True)]
            best = min(candidates, key=lambda x: x["trial_errors"])
            gain = best["original_errors"] - best["trial_errors"]
            if best["original_errors"] < 3 or gain < 2:
                continue
            # Older events with future timestamps must not become test evidence.
            entry["cursor"] = ledger.db.execute("SELECT max(seq) FROM audit").fetchone()[0]
            entry.update(best, state="waiting", previous=batch[-1][-1],
                         method=("repeat", "alternate")[candidates.index(best)])
            if ledger.idle_choice:
                relation = "match" if entry["method"] == "repeat" else "differ from"
                entry.update(prospective=True, question=f"Will the next check {relation} the previous outcome?")
        if testing_task(entry) and entry.get("prospective"):
            entry["effect_boundary"] = effect_boundary(ledger, scope[0])
        pending.append(((testing, gain, -batch[-1][0]), entry))
    if not pending:
        return None
    return max(pending, key=lambda pair: pair[0])[1]


def advance(ledger, now, trigger):
    selected = plan(ledger, now)
    if selected is None:
        return False
    with ledger.db:
        ledger.audit("forecast_inquiry", at=now, trigger=trigger, **selected)
    return True


def offer(selected):
    """Exclude the moving journal cursor from comparisons across proposal writes."""
    if selected is not None:
        selected = {k: v for k, v in selected.items() if k not in ("cursor", "effect_boundary")}
        selected["scope"] = list(selected["scope"])
    return selected
