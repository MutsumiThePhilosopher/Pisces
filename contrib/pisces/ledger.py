"""The local, single-writer control ledger and simulated workbench."""

import json
import re
import secrets
import sqlite3
import time
from statistics import median

import autobiography
import journal
import forecast_inquiry
import idle_study
from self_cpu import ProcessCPU
from concern import STREAMS
from attention import CPU_BUDGET_NS, CPU_FORECAST_MODES, EPISODE_MODES, PACED_MODES, EFFORT_SECONDS, RECALL_WINDOW, RESOURCE_MAX_AGE, changed_winner, rank
from prediction import FOUND, HISTORY_LIMIT, MISSING, action_costs, forecasts
from timing import COVERED, REVIEW_OFFSETS, TIMING_MODES, arrival_window, time_forecast

IDENTITY = "pisces"
ACTIONS = ("explore", "continue", "check", "reflect", "associate", "rest")
EFFECTS = {"check", "continue"}
SOURCES = {"expectation": "calendar", "health": "calendar", "confirmation": "workbench",
           "lookup": "workbench", "grant": "operator", "note": "journal", "resource": "host",
           **{name: spec[0] for name, spec in STREAMS.items()}}


def encode(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def validate_event(event):
    fields = {"id", "kind", "source", "at", "version", "visible_to", "subject", "value"}
    if not isinstance(event, dict) or event.keys() != fields:
        raise ValueError("event must have id, kind, source, at, version, visible_to, subject, value")
    for key in ("id", "subject", "kind", "source"):
        if not isinstance(event[key], str) or not re.fullmatch(r"[a-z0-9][a-z0-9._-]{0,63}", event[key]):
            raise ValueError(f"invalid event {key}")
    kind, value, audience = event["kind"], event["value"], event["visible_to"]
    if SOURCES.get(kind) != event["source"]:
        raise ValueError("event source does not own this kind")
    if (type(event["version"]) is not int or not 0 < event["version"] < 2**53
            or type(event["at"]) is not int or not 0 < event["at"] < 2**53):
        raise ValueError("invalid event version or time")
    if (not isinstance(audience, list) or not 1 <= len(audience) <= 8
            or any(not isinstance(name, str) or not re.fullmatch(r"[a-z0-9-]{1,32}", name)
                   for name in audience) or len(set(audience)) != len(audience)):
        raise ValueError("invalid visibility scope")
    if not isinstance(value, dict):
        raise ValueError("event value must be an object")
    match kind:
        case _ if kind in STREAMS:
            valid = (value.keys() == {"topic", "signal"} and isinstance(value["topic"], str)
                     and re.fullmatch(r"[a-z0-9][a-z0-9._-]{0,63}", value["topic"])
                     and value["signal"] in STREAMS[kind][1] and event["at"] <= int(time.time()))
        case "expectation":
            valid = (value.keys() == {"due", "label"} and type(value["due"]) is int
                     and 0 < value["due"] < 2**53 and isinstance(value["label"], str)
                     and 0 < len(value["label"]) <= 120)
        case "health":
            valid = value.keys() == {"healthy"} and type(value["healthy"]) is bool
        case "confirmation":
            valid = (value.keys() == {"expected_version"} and type(value["expected_version"]) is int
                     and value["expected_version"] >= 1)
        case "lookup":
            valid = (value.keys() == {"expected_version", "found"} and type(value["expected_version"]) is int
                     and value["expected_version"] >= 1 and type(value["found"]) is bool)
        case "grant":
            valid = (value.keys() == {"action", "allowed"} and isinstance(value["action"], str)
                     and value["action"] in EFFECTS and type(value["allowed"]) is bool)
        case "note":
            valid = (value.keys() == {"text"} and isinstance(value["text"], str)
                     and 0 < len(value["text"]) <= 400)
            valid = valid or (value.keys() == {"text", "withdrawn"}
                              and value["text"] == "" and value["withdrawn"] is True)
        case "resource":
            valid = (event["subject"] == "local-host" and value.keys() == {"cpu_busy_pct"}
                     and type(value["cpu_busy_pct"]) is int and 0 <= value["cpu_busy_pct"] <= 100)
    if not valid:
        raise ValueError(f"invalid {kind} value")


class Ledger:
    def __init__(self, path, *, replay=False, predictor="table", policy="baseline", attention="fixed", timing="fixed"):
        self.db = sqlite3.connect(path)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=FULL")
        self.db.execute("PRAGMA foreign_keys=ON")
        self.replay = replay
        self.predictor = predictor
        self.policy = policy
        self.attention = attention
        self.timing = timing
        self.gateway = None
        self.file_confirmations = None
        self.idle_choice = False
        self.idle_study = False
        self.follow_review = False
        self.study_reserve = None
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS runtime (epoch INTEGER NOT NULL);
            INSERT INTO runtime SELECT 0 WHERE NOT EXISTS (SELECT 1 FROM runtime);
            CREATE TABLE IF NOT EXISTS events (
                seq INTEGER PRIMARY KEY, id TEXT UNIQUE NOT NULL, body TEXT NOT NULL,
                disposition TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS facts (
                subject TEXT NOT NULL, stream TEXT NOT NULL, seq INTEGER NOT NULL REFERENCES events,
                PRIMARY KEY(subject, stream)
            );
            CREATE INDEX IF NOT EXISTS events_by_subject ON events(json_extract(body,'$.subject'), seq);
            CREATE TABLE IF NOT EXISTS audit (
                seq INTEGER PRIMARY KEY, kind TEXT NOT NULL, body TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS event_audit_key
                ON audit(json_extract(body,'$.id')) WHERE kind='event';
            CREATE TABLE IF NOT EXISTS candidates (
                id TEXT PRIMARY KEY, body TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS receipt_audit_candidate
                ON audit(json_extract(body,'$.candidate'),seq) WHERE kind='receipt';
            CREATE TABLE IF NOT EXISTS receipts (
                id TEXT PRIMARY KEY REFERENCES candidates, body TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS effects (
                subject TEXT NOT NULL, expectation TEXT NOT NULL, action TEXT NOT NULL,
                candidate TEXT UNIQUE NOT NULL REFERENCES candidates, observed TEXT NOT NULL,
                PRIMARY KEY(subject, expectation, action)
            );
            CREATE INDEX IF NOT EXISTS effects_by_subject_action ON effects(subject, action);
            CREATE TABLE IF NOT EXISTS file_workbench (
                singleton INTEGER PRIMARY KEY CHECK(singleton=1), run_id TEXT NOT NULL, mode TEXT NOT NULL,
                budget INTEGER, paused INTEGER NOT NULL DEFAULT 0
            );
            CREATE TABLE IF NOT EXISTS file_signouts (
                key TEXT PRIMARY KEY, candidate TEXT UNIQUE NOT NULL REFERENCES candidates,
                body TEXT NOT NULL, status TEXT NOT NULL, witness TEXT, reason TEXT,
                attempts INTEGER NOT NULL DEFAULT 0
            );
        """)
        with self.db:
            self.epoch = self.db.execute("UPDATE runtime SET epoch=epoch+1 RETURNING epoch").fetchone()[0]
            self.cpu = (ProcessCPU(self.epoch, include_children=attention == "reaped-cpu")
                        if attention in ("self-cpu", "reaped-cpu", *CPU_FORECAST_MODES) else None)
            self.audit("startup", epoch=self.epoch, replay=replay,
                       predictor=predictor, policy=policy, attention=attention, timing=timing,
                       sqlite=sqlite3.sqlite_version, source_id=self.db.execute("SELECT sqlite_source_id()").fetchone()[0])

    def audit(self, audit_kind, **body):
        self.db.execute("INSERT INTO audit(kind,body) VALUES (?,?)", (audit_kind, encode(body)))

    def ingest(self, event, *, received_at=None):
        validate_event(event)
        if received_at is not None and (type(received_at) is not int or not 0 < received_at < 2**53):
            raise ValueError("invalid local receipt time")
        body = encode(event)
        old = self.db.execute("SELECT body FROM events WHERE id=?", (event["id"],)).fetchone()
        if old:
            if old[0] != body:
                raise ValueError("event id already has different content")
            return {"status": "duplicate"}
        visible = IDENTITY in event["visible_to"]
        stream = event["kind"]
        if stream == "grant":
            stream += ":" + event["value"]["action"]
        if stream in STREAMS:
            stream += ":" + event["value"]["topic"]
        facts = self.facts(event["subject"]) if visible else {}
        current = facts.get(stream)
        disposition = "applied" if visible else "out_of_scope"
        if current and event["version"] <= current["version"]:
            disposition = "old_version"
        if visible and event["kind"] in {"confirmation", "lookup"}:
            if facts.get("expectation", {}).get("version") != event["value"]["expected_version"]:
                disposition = "old_expectation"
        with self.db:
            seq = self.db.execute("INSERT INTO events(id,body,disposition) VALUES (?,?,?)",
                                  (event["id"], body, disposition)).lastrowid
            if disposition == "applied":
                self.db.execute("INSERT INTO facts VALUES (?,?,?) ON CONFLICT DO UPDATE SET seq=excluded.seq",
                                (event["subject"], stream, seq))
            # Simulated workbench truth is private until the issued operation observes it.
            if visible and event["kind"] != "lookup":
                description = {k: event[k] for k in ("id", "source", "kind", "subject", "version", "at", "visible_to")}
                if received_at is not None:
                    description.update(received_at=received_at, received_epoch=self.epoch)
                if event["kind"] in {"expectation", "health", "grant", "confirmation", "resource"}:
                    description["value"] = event["value"]
                self.audit("event" if disposition == "applied" else "old_event", disposition=disposition, **description)
        return {"status": disposition}

    def facts(self, subject):
        rows = self.db.execute("SELECT stream,body FROM facts JOIN events USING (seq) WHERE subject=?", (subject,))
        return {row[0]: json.loads(row[1]) for row in rows}

    def observed(self, subject, expectation, action):
        row = self.db.execute("SELECT observed FROM effects WHERE subject=? AND expectation=? AND action=?",
                              (subject, expectation, action)).fetchone()
        return row[0] if row else None

    def feedback(self, subject, before_expectation, now):
        source = "file_confirmation" if self.file_confirmations is not None else "simulation"
        return self.db.execute("""
            SELECT effects.candidate, effects.observed FROM effects JOIN receipts ON receipts.id=effects.candidate
            WHERE subject=? AND action='check' AND expectation<>? AND observed IN (?,?)
              AND json_extract(receipts.body,'$.status')='applied'
              AND json_extract(receipts.body,'$.at')<=?
              AND coalesce(json_extract(receipts.body,'$.evidence.source'),'simulation')=?
            ORDER BY effects.rowid DESC LIMIT ?
        """, (subject, before_expectation, FOUND, MISSING, now, source, HISTORY_LIMIT)).fetchall()

    def drift_history(self, subject, target, now):
        # Only applied, same-subject appointment transitions advance the clock.
        # No lookup rows enter this query. A skipped check has no observation.
        source = "file_confirmation" if self.file_confirmations is not None else "simulation"
        rows = self.db.execute("""
            SELECT r.id, e.observed, coalesce(json_extract(r.body,'$.evidence.source'),'simulation')
            FROM events a LEFT JOIN effects e ON e.expectation=a.id AND e.subject=? AND e.action='check'
            LEFT JOIN receipts r ON r.id=e.candidate AND json_extract(r.body,'$.at')<=?
            WHERE a.seq < (SELECT seq FROM events WHERE id=?) AND a.disposition='applied'
              AND json_extract(a.body,'$.kind')='expectation' AND json_extract(a.body,'$.subject')=?
              AND json_extract(a.body,'$.at')<=?
            ORDER BY a.seq DESC LIMIT 64
        """, (subject, now, target, subject, now))
        return [(key, observed) if key and channel == source else (None, None) for key, observed, channel in rows]

    def resource(self, now):
        if self.cpu is not None:
            return self.cpu.poll(now)
        event = self.facts("local-host").get("resource")
        if event and 0 <= now - event["at"] <= RESOURCE_MAX_AGE:
            return {"id": event["id"], "at": event["at"], "origin": "simulated", **event["value"]}
        return None

    def forecast_cpu(self, predictions, now):
        rows = self.db.execute("""
            SELECT id, json_extract(body,'$.action'), json_extract(body,'$.controller_cpu_ns'), json_extract(body,'$.at')
            FROM receipts WHERE json_extract(body,'$.status')='applied'
              AND json_extract(body,'$.epoch')=? AND json_extract(body,'$.at') BETWEEN ? AND ?
              AND json_extract(body,'$.controller_cpu_ns') IS NOT NULL
            ORDER BY rowid DESC LIMIT 64
        """, (self.epoch, now-60, now))
        samples = {}
        for key, action, cost, at in rows:
            group = samples.setdefault(action, [])
            if action in predictions and len(group) < 5:
                group.append((key, cost, at))
        for action, group in samples.items():
            if not group:
                continue
            prior = {}
            if len(group) == 1 and self.attention == "warm-cpu" and self.epoch > 1:
                # Never compare raw process clocks across restarts. Only
                # completed durations can corroborate a new observation.
                previous = self.db.execute("""
                    SELECT r.id, json_extract(r.body,'$.controller_cpu_ns'), json_extract(r.body,'$.at')
                    FROM receipts r JOIN candidates c USING(id)
                    WHERE json_extract(r.body,'$.epoch')=? AND json_extract(r.body,'$.status')='applied'
                      AND json_extract(r.body,'$.action')=? AND json_extract(r.body,'$.at') BETWEEN ? AND ?
                      AND json_extract(r.body,'$.controller_cpu_ns') IS NOT NULL
                      AND json_extract(c.body,'$.workspace.mode')='warm-cpu'
                    ORDER BY r.rowid DESC LIMIT 2
                """, (self.epoch-1, action, now-60, group[0][2])).fetchall()
                if len(previous) == 2 and all((cost > CPU_BUDGET_NS) == (group[0][1] > CPU_BUDGET_NS)
                                              for _, cost, _ in previous):
                    group.extend(previous)
                    prior = dict(previous_epoch=self.epoch-1)
            if len(group) >= 2:
                predictions[action]["cpu_forecast"] = dict(
                    median_ns=round(median(cost for _, cost, _ in group)),
                    refs=[key for key, _, _ in group], **prior)

    def recent_units(self, now):
        return self.db.execute("""
            SELECT coalesce(sum(json_extract(body,'$.internal_units')), 0)
            FROM receipts WHERE json_extract(body,'$.status')='applied'
              AND json_extract(body,'$.at') > ? AND json_extract(body,'$.at') <= ?
        """, (now - EFFORT_SECONDS, now)).fetchone()[0]

    def recall_times(self, notes, now):
        if not notes:
            return []
        rows = self.db.execute("""
            SELECT json_extract(body,'$.memory_refs'), json_extract(body,'$.at') FROM receipts
            WHERE json_extract(body,'$.status')='applied'
              AND json_extract(body,'$.action') IN ('reflect', 'associate')
              AND json_extract(body,'$.at') BETWEEN ? AND ?
            ORDER BY rowid DESC LIMIT 8
        """, (now - RECALL_WINDOW, now))
        refs = [note["id"] for note in notes]
        return [row[1] for row in rows if json.loads(row[0]) == refs]

    def timing_forecast(self, target, now):
        # Limit first, then look up receipt times by indexed event ID. Do not
        # join hidden workbench truth or expose the transport clock as a source field.
        rows = self.db.execute("""
            SELECT e.body, json_extract(a.body,'$.received_at') FROM (
                SELECT seq, body FROM events
                WHERE disposition='applied' AND json_extract(body,'$.subject')=?
                  AND json_extract(body,'$.kind') IN ('expectation','health','confirmation')
                ORDER BY seq DESC LIMIT 96
            ) e LEFT JOIN audit a ON a.kind='event' AND json_extract(a.body,'$.id')=json_extract(e.body,'$.id')
            ORDER BY e.seq
        """, (target["subject"],)).fetchall()
        events = [(json.loads(body), stamp) for body, stamp in rows]
        if self.timing == "received":
            target, events = arrival_window(target, events, now)
            if target is None:
                return dict(state="unknown", reason="unrecorded_arrival", p_missing=None, support=[], censored=0)
        else:
            events = [event for event, _ in events]
        gaps = []
        if self.timing in COVERED:
            markers = self.db.execute("""
                SELECT json_extract(body,'$.gap') FROM audit
                WHERE kind='controller_resume' AND json_extract(body,'$.gap') IS NOT NULL
                ORDER BY seq DESC LIMIT 65
            """)
            gaps = [json.loads(row[0]) for row in markers]
            if len(gaps) == 65:
                # Earlier coverage is outside the retained window.
                cutoff = self.db.execute("""
                    SELECT max(max(json_extract(body,'$.gap.resumed_at'),
                                   coalesce(json_extract(body,'$.gap.last_record'),0))) FROM (
                        SELECT body FROM audit WHERE kind='controller_resume'
                          AND json_extract(body,'$.gap') IS NOT NULL ORDER BY seq DESC LIMIT -1 OFFSET 64
                    )
                """).fetchone()[0]
                gaps[-1] = dict(last_record=None, resumed_at=cutoff)
        return time_forecast(target, events, now,
                             change_point=self.timing in ("change-point", *COVERED), gaps=gaps,
                             coverage=self.timing in COVERED)

    def visible_after(self, facts, action):
        appointment = facts["expectation"]
        checked_at = 0
        if action == "continue":
            checked_at = self.db.execute("""
                SELECT json_extract(r.body,'$.at') FROM effects e JOIN receipts r ON r.id=e.candidate
                WHERE e.subject=? AND e.expectation=? AND e.action='check'
            """, (appointment["subject"], appointment["id"])).fetchone()[0]
        return max(appointment["value"]["due"], appointment["at"], checked_at,
                   facts.get("health", {}).get("at", 0), facts.get(f"grant:{action}", {}).get("at", 0))

    def snapshot(self, trigger, now):
        appointments = self.db.execute("""
            SELECT body FROM facts JOIN events USING (seq) WHERE stream='expectation'
            ORDER BY json_extract(body,'$.value.due'),seq
        """)
        target, condition, effect = None, "no_appointment", None
        for row in appointments:
            appointment = json.loads(row[0])
            subject = appointment["subject"]
            facts = self.facts(subject)
            confirmation = facts.get("confirmation")
            if confirmation and confirmation["value"]["expected_version"] == appointment["version"]:
                continue
            checked = self.observed(subject, appointment["id"], "check")
            if checked == FOUND:
                continue
            action = "continue" if checked else "check"
            ready = (self.visible_after(facts, action) if self.timing in COVERED
                     else appointment["value"]["due"])
            situation = "future" if now < ready else "unknown_source"
            if situation == "unknown_source" and facts.get("health", {}).get("value", {}).get("healthy"):
                situation = "overdue_checked" if checked else "overdue"
                granted = facts.get(f"grant:{action}", {}).get("value", {}).get("allowed")
                available = action != "continue" or self.gateway is None or self.gateway.available(subject, appointment["id"])
                if granted and available and self.observed(subject, appointment["id"], action) is None:
                    target, condition, effect = appointment, situation, action
                    break
            if target is None:
                target, condition = appointment, situation
        options = ["reflect", "associate", "rest"]
        if (self.idle_study and trigger in ("startup","timer") and condition=="no_appointment"
                and self.study_available(self.resource(now))):
            options.append("research")
        if effect:
            options.insert(0, effect)
        deps = self.dependencies(target["subject"]) if target else {}
        rows = self.db.execute("""
            SELECT body FROM facts JOIN events USING (seq) WHERE stream='note'
            AND json_extract(body,'$.at') <= ? AND json_extract(body,'$.value.withdrawn') IS NULL
            ORDER BY seq DESC LIMIT 3
        """, (now,))
        notes = [json.loads(row[0]) for row in rows]
        notes = [{"id": note["id"], "source": note["source"], "text": note["value"]["text"]} for note in notes]
        history = self.feedback(target["subject"], target["id"], now) if effect == "check" and self.predictor == "experience" else ()
        if effect == "check" and self.predictor in ("drift", "consolidated", "mixture", "lookahead"):
            history = self.drift_history(target["subject"], target["id"], now)
        predictions = forecasts(self.predictor, options, history)
        state = {"epoch": self.epoch, "target": target, "condition": condition, "options": options,
                 "dependencies": deps, "notes": notes, "trigger": trigger, "now": now,
                 "policy": self.policy, "forecasts": predictions}
        if self.timing in TIMING_MODES[1:] and target:
            state["timing"] = self.timing_forecast(target, now)
        if self.attention != "fixed":
            reading = self.resource(now)
            if (self.idle_choice and trigger in ("startup", "timer") and condition == "no_appointment"
                    and self.study_available(reading)):
                inquiry = forecast_inquiry.offer(forecast_inquiry.plan(self, now))
                if inquiry:
                    state["inquiry"] = inquiry
                    options.append("explore")
                    predictions["explore"] = dict(source="internal", external="unchanged", internal_units=1)
            memory = None
            if self.attention in EPISODE_MODES and self.idle_choice and self.study_available(reading):
                memory = autobiography.recall(self, state, now)
            if self.attention in CPU_FORECAST_MODES:
                self.forecast_cpu(predictions, now)
            if self.attention in PACED_MODES:
                state["recent_units"] = self.recent_units(now)
            state["workspace"] = rank(state, self.attention, reading, len(self.recall_times(notes, now)), memory)
            if state["workspace"]["broadcast"][0]["source"] == "episode":
                state["recollection"] = memory
        return state

    def dependencies(self, subject):
        dependencies = {}
        for kind, event in self.facts(subject).items():
            if kind in {"note", "lookup", "resource"} or kind.partition(":")[0] in STREAMS:
                continue
            dependencies[kind] = {"id": event["id"], "source": event["source"], "version": event["version"]}
            if kind.startswith("grant:"):
                dependencies[kind]["allowed"] = event["value"]["allowed"]
        return dependencies

    def propose(self, snapshot, decision, now):
        action = decision["action"]
        candidate = {
            "id": secrets.token_hex(12), "epoch": snapshot["epoch"], "action": action,
            "subject": snapshot["target"]["subject"] if snapshot["target"] else None,
            "condition": snapshot["condition"], "trigger": snapshot["trigger"],
            "dependencies": {k: v for k, v in snapshot["dependencies"].items()
                             if not k.startswith("grant:") or k == f"grant:{action}"},
            "expectation": snapshot["target"]["id"] if snapshot["target"] else None,
            "expires": now + 120, "decision": decision,
            "memory_refs": [note["id"] for note in snapshot["notes"]] if action in {"reflect", "associate"} else [],
            "prediction": snapshot["forecasts"][action],
            "alternatives": snapshot["forecasts"], "policy": snapshot["policy"],
        }
        if self.attention in CPU_FORECAST_MODES or action=="research":
            candidate["controller_start_ns"] = time.process_time_ns()
        if action == "check" and self.file_confirmations is not None:
            # Rejected checks have no observation to identify their channel.
            candidate["check_source"] = "file_confirmation"
        if action == "check" and self.idle_choice:
            trial = forecast_inquiry.predict_trial(self, candidate, now)
            if trial is not None:
                candidate["trial"] = trial
        if action == "explore":
            candidate["inquiry"] = snapshot["inquiry"]
        if "recollection" in snapshot and action in ("reflect", "associate"):
            candidate["recollection"] = snapshot["recollection"]
            # A competing journal entry is not necessarily part of this memory.
            candidate["memory_refs"] = candidate["recollection"].get("note_refs", [])
        if snapshot["policy"] == "value":
            candidate["action_costs"] = action_costs(snapshot["forecasts"])
        if "workspace" in snapshot:
            workspace = snapshot["workspace"]
            candidate["workspace"] = {**workspace, "consumed": workspace["broadcast"][0]}
        if "timing" in snapshot:
            candidate["timing"] = snapshot["timing"]
        with self.db:
            self.db.execute("INSERT INTO candidates VALUES (?,?)", (candidate["id"], encode(candidate)))
            self.audit("prediction", **candidate)
        return candidate

    def candidate(self, candidate_id):
        row = self.db.execute("SELECT body FROM candidates WHERE id=?", (candidate_id,)).fetchone()
        if not row:
            raise ValueError("unknown candidate")
        return json.loads(row[0])

    def receipt(self, candidate_id):
        row = self.db.execute("SELECT body FROM receipts WHERE id=?", (candidate_id,)).fetchone()
        return json.loads(row[0]) if row else None

    def recent_reviews(self):
        reviewed = set()
        for row in self.db.execute("""
            SELECT json_extract(c.body,'$.recollection.review') FROM receipts r JOIN candidates c USING(id)
            WHERE json_extract(r.body,'$.status')='applied'
              AND json_extract(c.body,'$.recollection.review') IS NOT NULL
            ORDER BY r.rowid DESC LIMIT 64
        """):
            reviewed.add(tuple(json.loads(row[0])))
        return reviewed

    def refusal(self, candidate, now, *, recovering=False):
        action, subject = candidate["action"], candidate["subject"]
        current = self.dependencies(subject) if subject else {}
        grant_key = f"grant:{action}"
        expected = candidate["dependencies"]
        if candidate["epoch"] != self.epoch and not recovering:
            return "old_epoch"
        if now >= candidate["expires"]:
            return "expired"
        memory = candidate.get("recollection", {})
        if "follow" in memory and memory != autobiography.follow_memory(self, now):
            return "follow_memory_changed"
        review = memory.get("review")
        if review:
            if tuple(review) in self.recent_reviews():
                return "already_reviewed"
            original = self.candidate(review[0])
            report = autobiography.report_after_check(self, review[0], original["expectation"],
                                                       original["subject"], now)
            expected_report = (review[1], memory["confirmed_at"], memory.get("learned_at"), memory.get("learned_epoch"))
            if report != expected_report:
                return "review_not_visible"
            note = journal.visible(self.facts(original["subject"]).get("note"), now)
            if (note["id"] if note else None) != review[2]:
                return "changed_note"
        if action in EFFECTS and not current.get(grant_key, {}).get("allowed"):
            return "revoked_or_ungranted"
        if any(current.get(key) != expected.get(key) for key in ("expectation", "health", "confirmation", grant_key)):
            return "changed_dependency"
        if action in EFFECTS and self.timing in COVERED and now < self.visible_after(self.facts(subject), action):
            return "not_yet_visible"
        if action in EFFECTS and self.observed(subject, candidate["expectation"], action):
            return "effect_already_applied"
        discretionary = action in ("explore","research") or "recollection" in candidate
        if discretionary and self.study_reserve and self.study_reserve.poll(admission=True)["pause_study"]:
            return "study_paused"
        if memory and "workspace" not in candidate:
            current_view = self.snapshot(candidate["trigger"], now)
            if current_view["condition"] != "no_appointment" or not self.study_available(self.resource(now)):
                return "idle_interrupted"
            self.offer_idle(current_view, now, remember=True)
            if current_view.get("recollection") != memory:
                return "recollection_changed"
        if "workspace" in candidate and not recovering:
            current_workspace = self.snapshot(candidate["trigger"], now).get("workspace")
            if not current_workspace or changed_winner(candidate["workspace"], current_workspace):
                return "superseded_broadcast"
        # The default path has no workspace to invalidate a stale recall.
        # Check the notes actually used, not unrelated changes in the journal.
        for note_id in candidate.get("memory_refs", []):
            live = self.db.execute("""
                SELECT 1 FROM events e JOIN facts f USING(seq)
                WHERE e.id=? AND f.stream='note' AND json_extract(e.body,'$.at')<=?
                  AND json_extract(e.body,'$.value.withdrawn') IS NULL
            """, (note_id, now)).fetchone()
            if live is None:
                return "changed_note"
        return None

    def record_receipt(self, candidate, now, *, error=None, actual="unchanged", **details):
        candidate_id, action, subject = (candidate[k] for k in ("id", "action", "subject"))
        receipt = {"candidate": candidate_id, "epoch": self.epoch, "at": now, "action": action, "subject": subject, **details}
        if error:
            receipt.update(status="rejected", reason=error)
        else:
            if action in EFFECTS:
                self.db.execute("INSERT INTO effects VALUES (?,?,?,?,?)",
                                (subject, candidate["expectation"], action, candidate_id, actual))
            if "controller_start_ns" in candidate and candidate["epoch"] == self.epoch:
                elapsed = time.process_time_ns() - candidate["controller_start_ns"]
                if elapsed >= 0:
                    receipt["controller_cpu_ns"] = elapsed
                    estimate = candidate["prediction"].get("cpu_forecast")
                    if estimate:
                        receipt["cpu_error_ns"] = elapsed - estimate["median_ns"]
            units = int(action != "rest")
            receipt.update(status="applied", observed=actual, internal_units=units,
                           memory_refs=candidate["memory_refs"],
                           external_match=actual == candidate["prediction"]["external"],
                           internal_match=units == candidate["prediction"]["internal_units"])
            if action == "check" and "p_found" in candidate["prediction"]:
                if "p_high" in candidate["prediction"]:
                    receipt["prediction_error"] = int(actual == FOUND) - candidate["prediction"]["p_found"]
                if "trial" in candidate:
                    receipt["trial_brier"] = (candidate["trial"]["p_found"] - (actual == FOUND)) ** 2
                receipt["forecast_brier"] = (candidate["prediction"]["p_found"] - (actual == FOUND)) ** 2
        self.db.execute("INSERT INTO receipts VALUES (?,?)", (candidate_id, encode(receipt)))
        self.audit("receipt", **receipt)
        return receipt

    def offer_idle(self, view, now, *, remember):
        """Use the same fixed-attention ordering at proposal and admission."""
        if ("workspace" in view or view["trigger"] not in ("startup", "timer")
                or view["condition"] != "no_appointment" or not (remember or self.idle_choice)
                or not self.study_available(self.resource(now))):
            return
        if self.idle_choice:
            inquiry = forecast_inquiry.offer(forecast_inquiry.plan(self, now))
            if inquiry:
                view["inquiry"] = inquiry
                view["options"].append("explore")
                view["forecasts"]["explore"] = dict(source="internal", external="unchanged", internal_units=1)
                return
        if remember:
            memory = autobiography.recall(self, view, now)
            if memory:
                view["recollection"] = memory

    def can_explore(self, now):
        return (self.idle_choice and self.snapshot("timer", now)["condition"] == "no_appointment"
                and self.study_available(self.resource(now)))

    def study_available(self, reading):
        return ((reading or {}).get("cpu_busy_pct", 0) < 80
                and (self.study_reserve is None or not self.study_reserve.poll()["pause_study"]))

    def settle(self, candidate_id, now):
        receipt = self.receipt(candidate_id)
        if receipt:
            return receipt
        candidate = self.candidate(candidate_id)
        action, subject = candidate["action"], candidate["subject"]
        if action == "continue" and self.gateway is not None:
            return self.gateway.settle(candidate, now)
        with self.db:
            error = self.refusal(candidate, now)
            if error:
                return self.record_receipt(candidate, now, error=error)
            if action=="research":
                if (not self.idle_study or candidate["trigger"] not in ("startup","timer")
                        or candidate["condition"]!="no_appointment" or "research" not in candidate["alternatives"]):
                    return self.record_receipt(candidate, now, error="research_not_offered")
                return idle_study.settle_research(self,candidate,now)
            if action == "explore":
                if not self.can_explore(now):
                    return self.record_receipt(candidate, now, error="idle_interrupted")
                selected = forecast_inquiry.plan(self, now)
                if not selected or forecast_inquiry.offer(selected) != candidate["inquiry"]:
                    return self.record_receipt(candidate, now, error="inquiry_changed")
                self.audit("forecast_inquiry", at=now, trigger=candidate_id, **selected)
                return self.record_receipt(candidate, now, inquiry_state=selected["state"])
            actual = "backup_prepared" if action == "continue" else "unchanged"
            if action == "check":
                if self.file_confirmations is not None:
                    try:
                        found, evidence = self.file_confirmations.read(candidate)
                    except (OSError, ValueError):
                        return self.record_receipt(candidate, now, error="file_confirmation_unverified")
                    return self.record_receipt(candidate, now, actual=FOUND if found else MISSING, evidence=evidence)
                facts = self.facts(subject)
                # Keep lookup timing private until an authorized check runs.
                record = facts.get("lookup", {})
                lookup = record.get("value", {})
                matches = lookup.get("expected_version") == facts["expectation"]["version"]
                if self.timing in COVERED and matches and record["at"] > now:
                    return self.record_receipt(candidate, now, error="lookup_not_yet_visible")
                found = matches and lookup.get("found")
                actual = FOUND if found else MISSING
            return self.record_receipt(candidate, now, actual=actual)

    def next_deadline(self, now):
        rows = self.db.execute("SELECT body FROM facts JOIN events USING (seq) WHERE stream='expectation'")
        offsets = REVIEW_OFFSETS if self.timing in TIMING_MODES[1:] else (0,)
        upcoming = []
        for row in rows:
            event = json.loads(row[0])
            due = event["value"]["due"]
            facts = self.facts(event["subject"])
            confirmation = facts.get("confirmation")
            if confirmation and confirmation["value"]["expected_version"] == event["version"]:
                continue
            checked = self.observed(event["subject"], event["id"], "check")
            if self.timing in COVERED and checked != FOUND:
                ready = self.visible_after(facts, "continue" if checked else "check")
                if ready > now:
                    upcoming.append(ready)
                    continue
            if checked:
                continue
            upcoming.extend(due + offset for offset in offsets if due + offset > now)
        return min(upcoming, default=None)

    def status(self):
        state = self.snapshot("status", int(time.time()))
        state["effects"] = [dict(row) for row in self.db.execute("SELECT * FROM effects ORDER BY rowid")]
        state["candidates"] = [json.loads(row[0]) for row in self.db.execute("SELECT body FROM candidates ORDER BY rowid")]
        state["receipts"] = [json.loads(row[0]) for row in self.db.execute("SELECT body FROM receipts ORDER BY rowid")]
        if self.gateway is not None:
            state["file_workbench"] = self.gateway.status()
        if self.file_confirmations is not None:
            state["check_source"] = "file_confirmations"
        return state
