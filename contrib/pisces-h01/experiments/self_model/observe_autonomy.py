"""Stream a scoped read-only evidence view of a signed autonomy run."""
import argparse
import json
from os import fsencode
from pathlib import Path
import time

from pisces_h01 import events
from pisces_h01.adapter import Adapter
from pisces_h01.codec import Fault, Rejected, hashed, uid
from pisces_h01.config import Control
from pisces_h01.continuity.diagnostics import REPORTED_COMMAND_FAULTS
from pisces_h01.continuity.feedback import confirmed_delivery
from pisces_h01.continuity.journal import View, parents
from pisces_h01.continuity.public import read_outcomes
from pisces_h01.continuity.stage import stamp, verified_publication
from pisces_h01.runtime import reading
from pisces_h01.store import References


CARE_CARDS = {"common_care_concern", "common_self_regulation"}
DETAILS = {
    "thread.created": ("thread",),
    "thread.resumed": ("thread", "reason"),
    "workset.committed": ("thread", "changed"),
    "focus.acquired": ("thread", "role"),
    "focus.yielded": ("thread", "role", "reason"),
    "runtime.closed": ("reason", "initial_reason", "control_reason", "attempted", "returned", "blocked", "operator_review"),
    "runtime.control": ("reason", "role"),
    "runtime.stopped": ("used", "remaining", "pending"),
}
READBACKS = {
    "observation.recorded": "observer",
    "prediction.resolved": "engine",
    "issue.changed": "engine",
    "web.received": "observer",
}
INPUT_SOURCE = {"desktop.sensor": "desktop", "paired.dm": "paired"}
COMPUTE_EVENTS = {
    "compute.reserved", "compute.started", "input.presented", "compute.terminal",
    "compute.unknown", "compute.reconciled",
}
CORRESPONDENCE = {"reply", "part", "followup"}
SERVICE_OUTCOMES = {"local_final", "failed", "stale", "drain", "revoked", "time_margin", "budget", "yield",
                    "proposal_rejected", "output_limit", "rejected", "unknown", "completed"}
RELAY_DIAGNOSTICS = {
    "admission_failure", "bad_frame", "budget_exhausted", "context_budget", "context_profile", "event_dm_scope",
    "feedback_scope", "grant_scope", "history_scope", "native_model_pin", "permit_unavailable",
    "reconciliation_required", "role_binding", "role_stopped", "run_changed", "run_required", "session_unavailable",
    "source_scope", "stale_before_dispatch", "stale_observation_readset", "stale_revision", "time_margin",
    "workspace_scope", "unit_domain", "source_domain", "provider_role", "provider_domain", "provider_unverified",
    "operator_stop",
    "drain_before_admission", "presentation_scope", "packet_scope", "request_scope", "TypeError", "ValueError",
    "KeyError", "TimeoutError", "PermissionError", "FileNotFoundError", "OSError",
}


def select(data, keys):
    return {key: data[key] for key in keys if key in data}


class ObservationStream:
    def __init__(self, control, grant, *, file_bindings=None, service_status=False):
        self.control = control
        self.grant = uid(grant)
        self.adapter = Adapter(control)
        self.view = View(control)
        self.scope = None
        self.stopped = False
        self.offset = 0
        self.care = {}
        self.elected = {}
        self.web_readbacks = set()
        self.file_bindings = {uid(observation): uid(action) for observation, action in (file_bindings or {}).items()}
        self.expected_publications = set(self.file_bindings.values())
        self.publications = {}
        self.service_status = service_status

    def concerns(self, changes):
        for change in changes:
            if change["collection"] == "workspace":
                data = change["data"]["content"]
                if data["kind"] in CARE_CARDS:
                    self.care[change["id"]] = dict(kind=data["kind"], target=data["target"],
                                                  refs=data["refs"], content_digest=hashed(data["data"]))
            if change["collection"] == "cursor" and change["id"] == "board":
                selected = {i: self.care[i] for i in change["data"]["selected"] if i in self.care}
                changed = {i: v for i, v in selected.items() if self.elected.get(i) != v}
                retired = sorted(self.elected.keys() - selected.keys())
                self.elected = selected
                return dict(elected=changed, retired=retired) if changed or retired else None
        return None

    def correspondence(self, payload, event, *, references):
        records = []
        event_parents = set(parents(event, payload))
        for change in payload["changes"]:
            collection, row = change["collection"], change["data"]
            if collection not in CORRESPONDENCE:
                continue
            if (row["grant"], row["epoch"]) != (event["grant"], event["epoch"]):
                continue
            record = dict(id=change["id"], kind=collection, state=row["state"])
            if collection == "reply":
                record.update(select(row, ("source", "thread", "unit", "completed_parts")))
                record["purpose"] = "reply"
            elif collection == "part":
                record.update(select(row, ("group", "index", "total", "thread", "request", "purpose")))
            else:
                record.update(select(row, ("reply", "thread")))
            notice = row.get("notice")
            if collection in ("reply", "part") and row["state"] in ("sent", "simulated"):
                record["receipt_status"] = "unverified"
                if notice in event_parents:
                    try:
                        options = (dict(reply_to=row["incoming"], address=row["ticket"]["address"])
                                   if collection == "reply" else {})
                        confirmed_delivery(references, row, row["state"] == "sent", **options)
                    except (Fault, Rejected, KeyError, TypeError):
                        pass
                    else:
                        record.update(delivery_ref=notice, receipt_status="verified")
            records.append(record)
        return {"correspondence": records} if records else None

    def continuity_record(self, ref, references):
        e = self.view.events[ref]
        scope = (e["boot"], e["epoch"], e["grant"])
        kind = e["kind"]
        if self.scope is None and kind == "runtime.opened" and e["grant"] == self.grant:
            self.scope = scope
        if scope != self.scope:
            # A newer owner closes the observation window even if the
            # previous runtime did not publish a normal stop.
            self.stopped = self.scope is not None and kind == "runtime.opened"
            return None
        payload = self.view.detail(ref)
        if kind in ("workspace.selected", "workspace.broadcast"):
            detail = self.concerns(payload["changes"])
        elif kind == "focus.arbitration":
            detail = {"choices": [
                select(c["data"], ("subject", "lease", "state", "opportunity"))
                for c in payload["changes"] if c["collection"] == "runtime"
            ], "reason": payload["facts"].get("decision", {}).get("reason")}
        elif kind == "inbox.ingested":
            entries = []
            for change in payload["changes"]:
                if change["collection"] != "inbox":
                    continue
                row = change["data"]
                obs = row["observation"]
                entries.append(dict(input=change["id"], ordinal=row["ordinal"],
                                    received_at_ms=row["received"],
                                    source_type=INPUT_SOURCE.get(obs["source"], "other"),
                                    **select(obs, ("phase", "coverage", "occurred"))))
            detail = {"entries": entries}
        elif kind in COMPUTE_EVENTS:
            detail = {"units": [select(c["data"], ("role", "thread", "state", "provider", "accounting")) |
                                {"request": c["id"], "receipt": select(c["data"].get("receipt") or {},
                                 ("model", "state", "usage", "remote_end", "harness_end"))}
                                for c in payload["changes"] if c["collection"] == "unit"]}
            if kind == "input.presented":
                detail["inputs"] = payload["facts"].get("inputs", [])
                if self.service_status:
                    detail["wire_sha256"] = payload["facts"]["hash"]
        elif kind.partition(".")[0] in CORRESPONDENCE:
            detail = self.correspondence(payload, e, references=references)
        elif kind in ("action.dispatching", "action.terminal", "action.rejected", "action.unknown", "action.reconciled"):
            actions = []
            action_parents = parents(e, payload)
            for change in payload["changes"]:
                if change["collection"] != "action":
                    continue
                action = change["data"]
                summary = select(action, ("thread", "request", "capability", "state", "rc", "attempts", "reason"))
                if self.service_status and action.get("call"):
                    summary["call_sha256"] = hashed(action["call"])
                fault = action.get("reported_command_fault")
                if self.service_status and type(fault) is str and fault in REPORTED_COMMAND_FAULTS:
                    summary["reported_command_fault"] = fault
                summary.update(action=change["id"], effects=[
                    select(effect, ("operation", "receipt")) for effect in action.get("effects", [])
                ])
                if kind == "action.terminal" and action["state"] == "finished":
                    # A window observation has its own producer. Only a
                    # successful receipt explicitly adopted by this action
                    # can be attributed to the action.
                    reads = read_outcomes(action, action_parents)
                    summary["verified_readback_refs"] = sorted(
                        ref for ref, status in reads.items() if status == "ok" and ref in self.web_readbacks)
                    if ref in self.expected_publications and verified_publication(action):
                        self.publications[ref] = {plan["path"]: plan["after"] for plan in action["published"]}
                actions.append(summary)
            detail = {"actions": actions}
        elif kind == "runtime.opened":
            detail = {"started": True}
        elif kind == "focus.yielded" and self.service_status:
            detail = select(payload["facts"], DETAILS[kind])
            service, = (row["data"] for row in payload["changes"] if row["collection"] == "service")
            reason = service.get("reason")
            detail["service"] = dict(finish=reason if reason in SERVICE_OUTCOMES else "other",
                                     exit_code=service["code"], native_run=bool(service["run"]),
                                     units=len(service["units"]), jobs=len(service["jobs"]),
                                     diagnostics=[error if error in RELAY_DIAGNOSTICS else "other"
                                                  for error in service["errors"]])
        elif kind in DETAILS:
            detail = select(payload["facts"], DETAILS[kind])
        else:
            return None
        if kind == "runtime.stopped":
            self.stopped = True
        if detail is None:
            return None
        return dict(source="continuity", kind=kind, ref=ref, at_ms=e["ingested"], elapsed_ms=e["elapsed_ms"],
                    grant=self.grant, refs=parents(e, payload), details=detail)

    def readback_record(self, row, db):
        e = events.verify(self.control, self.adapter.original(db, row["id"]))
        if e["mode"] != "actual" or e["producer"] != READBACKS.get(e["kind"].removeprefix("h01.")):
            return None
        payload = e["payload"]
        detail = select(payload, ("covered", "matcher", "status", "prediction", "issue"))
        detail["attribution"] = "window_observation"
        if e["kind"] == "h01.web.received":
            detail["digest"] = payload["digest"]
            if detail["status"] == "ok":
                self.web_readbacks.add(e["event_id"])
        publication = self.file_bindings.get(e["event_id"])
        if publication in self.publications and e["kind"] == "h01.observation.recorded":
            if self.matches_publication(payload, self.publications[publication]):
                detail["verified_publication_ref"] = publication
        if payload.get("actual") in ("yes", "no"):
            detail["actual"] = payload["actual"]
        if isinstance(payload.get("detail"), dict) and "value" in payload["detail"]:
            detail["value_digest"] = hashed(payload["detail"]["value"])
        return dict(source="native_observation", kind=e["kind"], ref=e["event_id"], at_ms=e["observed_at"],
                    grant=self.grant, refs=e["causal_refs"], details=detail)

    def matches_publication(self, payload, publication):
        sample = payload.get("detail", {})
        if (payload.get("matcher") != "file/v1" or payload.get("covered") is not True
                or sample.get("exists") is not True or not sample.get("sha256")):
            return False
        path = self.control.work / self.control.cfg["probe_dir"] / payload["object"]
        key = stamp(fsencode(path.relative_to(self.control.identity)))
        return publication.get(key) == sample["sha256"]

    def poll(self):
        if self.stopped or not self.control.view.exists():
            return []
        result = []
        with reading(self.control) as db:
            references = References(self.adapter, db)
            self.view.consume(references)
            readback_slots = ", ".join("?" for _ in READBACKS)
            rows = db.execute(
                "SELECT s.id, s.kind, e.kind AS observed_kind FROM steps s "
                "LEFT JOIN events e ON e.id=s.id WHERE s.branch=? AND s.visible=1 AND s.seq>? AND s.seq<=? "
                f"AND (s.kind='continuity.event' OR e.kind IN ({readback_slots})) ORDER BY s.seq",
                (self.control.root, self.offset, self.view.cursor, *READBACKS),
            )
            for row in rows:
                if row["kind"] == "continuity.event":
                    event = self.continuity_record(row["id"], references)
                elif self.scope:
                    event = self.readback_record(row, db)
                else:
                    event = None
                if event is not None:
                    result.append(event)
                if self.stopped:
                    break
            self.offset = self.view.cursor
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control", type=Path, required=True)
    parser.add_argument("--grant", required=True)
    parser.add_argument("--seconds", type=int, default=7290, metavar="1..7290")
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.seconds <= 7290:
        parser.error("observation window must be between 1 and 7290 seconds")
    stream = ObservationStream(Control(args.control), args.grant)
    deadline = time.monotonic() + args.seconds
    while True:
        for event in stream.poll():
            print(json.dumps(event, sort_keys=True), flush=True)
        remaining = deadline - time.monotonic()
        if args.once or stream.stopped or remaining <= 0:
            break
        time.sleep(min(2, remaining))
    return 0 if stream.stopped or args.once and stream.scope else 1


if __name__ == "__main__":
    raise SystemExit(main())
