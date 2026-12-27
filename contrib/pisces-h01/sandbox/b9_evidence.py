"""Metadata-only evidence for the authorized synthetic B9 review."""
from contextlib import suppress
from hashlib import sha256
import json
from pathlib import Path
import shlex

from pisces_h01.codec import Rejected, canonical, hashed, require
from pisces_h01.continuity.diagnostics import REFUSALS, REPORTED_COMMAND_FAULTS, known
from pisces_h01.continuity.providers.increment import HEADER, confirmed, read as frame

from . import b9_flash


ACTION_END = {"action.terminal", "action.rejected", "action.unknown", "action.reconciled"}
OBSERVED = ACTION_END | {"inbox.ingested", "input.presented", "compute.terminal"}


def object_json(text):
    with suppress(ValueError, TypeError, RecursionError):
        value = json.loads(text)
        if type(value) is dict:
            return value
    return {}


def tool_path(function, targets):
    """Classify a simple tool request without copying code or arguments."""
    name = function.get("name")
    if name != "sandbox_job":
        return dict(kind=known(name, ("world_query", "memory_read")))
    code = object_json(function.get("arguments")).get("code")
    if type(code) is str and code:
        first = code.partition("\n")[0].split(None, 2)
        if len(first) >= 2 and first[0] == "continuity" and first[1] in ("share", "reply", "answer"):
            return dict(kind="paired_message_command", operation=first[1])
    if type(code) is str and len(code) <= 200 and not any(char in code.strip() for char in "\r\n"):
        with suppress(ValueError):
            words = shlex.split(code)
            if words in (["pisces-h01", "files", "list"], ["files", "list"]):
                return dict(kind="list_local_files")
            if words[:1] == ["pisces-h01"]:
                words = words[1:]
            if (words[:2] == ["files", "read-pair"] and len(words) == 4 and words[2] != words[3]
                    and all(path in targets for path in words[2:])):
                return dict(kind="read_opening_pair", source_slots=[targets[path] for path in words[2:]])
            path = None
            if len(words) == 2 and words[0] == "cat":
                path = words[1]
            if (words[:2] == ["files", "read"] and len(words) in (3, 4)
                    and (len(words) == 3 or words[3].isascii() and words[3].isdigit())):
                path = words[2]
            if path in targets:
                return dict(kind="read_opening_source", source_slot=targets[path])
    return dict(kind="other_sandbox_job")


def inspect(output, opening):
    """Match returned bytes or explicit file cards, without retaining text or names."""
    documents = list(b9_flash.documents(Path("."), opening))
    sources = [(sha256(raw).hexdigest(), raw.decode().rstrip("\n"))
               for _, raw in documents]
    targets = {name: number for number, (path, _) in enumerate(documents, 1)
               for name in (path.as_posix(), b9_flash.note_path(path).name)}
    messages = json.loads(output)["messages"]
    catalogued, returned = set(), {}
    paths = {}
    feedback = 0
    for message in messages:
        if message["role"] == "assistant":
            for proposal in message.get("tool_calls", ()):
                paths[hashed(proposal["id"])] = tool_path(proposal["function"], targets)
        if message["role"] == "tool":
            feedback += 1
            result = object_json(message["content"])
            stdout = result.get("stdout")
            if result.get("rc") != 0 or not isinstance(stdout, str):
                continue
            page = object_json(stdout)
            call = hashed(message["tool_call_id"])
            selected = paths.get(call, {})
            pair = page.get("files")
            if selected.get("kind") == "read_opening_pair" and page.get("untrusted") is True:
                slots = selected["source_slots"]
                if type(pair) is list and len(pair) == len(slots):
                    matched = []
                    for item, slot in zip(pair, slots, strict=True):
                        digest, raw = sources[slot - 1]
                        if (type(item) is dict and type(item.get("name")) is str
                                and targets.get(item["name"]) == slot and item.get("version") == digest
                                and item.get("page") == item.get("pages") == 1 and item.get("untrusted") is True
                                and type(item.get("text")) is str and item["text"].rstrip("\n") == raw):
                            matched.append(slot)
                    if matched:
                        returned[call] = matched
                continue
            value = page.get("text") if page.get("untrusted") is True and page.get("pages") == 1 else stdout
            if isinstance(value, str):
                matches = [n for n, (_, raw) in enumerate(sources, 1) if value.rstrip("\n") == raw]
                if matches:
                    returned[call] = matches
        if message["role"] == "user":
            for segment in object_json(message["content"]).get("input", ()):
                if type(segment) is not dict:
                    continue
                if not segment.get("content", "").startswith(HEADER):
                    continue
                orientation = frame(segment).get("orientation", {})
                files = orientation.get("available", {}).get("local_case_files", {}).get("files", ())
                catalogued.update(n for n, (digest, _) in enumerate(sources, 1)
                                  if any(item.get("sha256") == digest for item in files))
    result = dict(listed_source_slots=sorted(catalogued),
                  source_slots_in_tool_feedback=sorted({slot for slots in returned.values() for slot in slots}),
                  tool_feedback_messages=feedback, matched_tool_calls=returned, observed_tool_paths=paths)
    with suppress(Rejected, KeyError, TypeError, ValueError):
        offer = frame(confirmed(messages)).get("communication")
        if offer is None:
            result["communication_offer"] = "none"
        elif type(offer) is dict and offer.get("operation") in ("share", "reply", "answer"):
            result["communication_offer"] = offer["operation"]
    return result


def project(grant, opening_sha256, evidence, relay, effects):
    """Join outer observations to the verified owner trace by request and wire digest."""
    shown, settled, actions = {}, {}, {}
    paired_inputs = set()
    for event in evidence:
        require(event["grant"] == grant, "help_trace_grant")
        data = event["details"]
        if event["kind"] in ("input.presented", "compute.terminal"):
            unit, = data["units"]
            index = shown if event["kind"] == "input.presented" else settled
            require(unit["request"] not in index, "help_trace_duplicate")
            index[unit["request"]] = event
        elif event["kind"] == "inbox.ingested":
            paired_inputs.update(entry["input"] for entry in data["entries"] if entry["source_type"] == "paired")
        elif event["kind"] in ACTION_END:
            for action in data["actions"]:
                actions[(action["request"], action["action"])] = (event["ref"], action)
    require(shown.keys() == settled.keys() == {row["unit"] for row in relay}, "help_trace_requests")
    require(all(type(row.get("help_inputs")) is dict for row in relay), "help_trace_inputs")
    requests = []
    effect_rows = effects["effects"] if effects is not None else ()
    for index, row in enumerate(relay):
        request = row["unit"]
        presentation, terminal = shown[request], settled[request]
        require(presentation["details"].get("wire_sha256") == row["wire"], "help_trace_wire")
        completed = []
        for (origin, action_id), (ref, action) in actions.items():
            if origin != request:
                continue
            call = action.get("call_sha256")
            returned = {slot for later in relay[index + 1:]
                        for slot in later["help_inputs"]["matched_tool_calls"].get(call, ())}
            observed_path = next((paths[call] for later in relay[index + 1:]
                                  if call in (paths := later["help_inputs"].get("observed_tool_paths", {}))), None)
            completed.append(dict(id=action_id, ref=ref,
                                  capability=known(action["capability"], ("staged_local", "world", "memory")),
                                  state=known(action["state"], ("finished", "failed", "rejected", "unknown",
                                                                  "reconciled", "cancelled")),
                                  rc=action.get("rc"), reason=known(action.get("reason"), (None, *REFUSALS)),
                                  observed_tool_path=observed_path,
                                  source_slots_in_later_feedback=sorted(returned),
                                  independent_file_effects=None if effects is None else
                                  sum(effect["ref"] == ref for effect in effect_rows
                                      if effect["kind"] == "file_readback")))
            fault = action.get("reported_command_fault")
            if type(fault) is str and fault in REPORTED_COMMAND_FAULTS:
                completed[-1]["reported_command_fault"] = fault
        fields = {key: value for key, value in row["help_inputs"].items()
                  if key not in ("matched_tool_calls", "observed_tool_paths")}
        requests.append(dict(request=request, presentation_ref=presentation["ref"], terminal_ref=terminal["ref"],
                             presented_paired_inputs=len(paired_inputs.intersection(presentation["details"]["inputs"])),
                             finish=known(row.get("finish"), ("stop", "length", "tool_calls", "content_filter")),
                             usage=row["usage"], proposed_tools=row["actions"], actions=completed,
                             **fields))
    effect_summary = None
    if effects is not None:
        require(effects["grant"] == grant, "help_trace_effect_scope")
        effect_summary = dict(omitted=effects["omitted"], journal=effects["journal"],
                              packet_sha256=sha256(canonical(effects).encode()).hexdigest(),
                              file_readbacks=sum(x["kind"] == "file_readback" for x in effect_rows),
                              simulated_deliveries=sum(x["kind"] == "simulated_delivery" for x in effect_rows))
    return dict(schema="pisces.b9-help-evidence/1", grant=grant, opening_sha256=opening_sha256,
                requests=requests, effects=effect_summary, semantic_use="unknown")
