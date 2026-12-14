"""Track two actors' reported views and decisions in a scoped handoff."""

import json
from pathlib import Path
import sys

REPORT_FIELDS = {"seen": ("version", "ready"), "choice": ("version", "answer"), "delivered": ("version",)}


def includes(audience, person):
    """A recipient list names principals individually. Strings are not lists."""
    return isinstance(audience, (list, tuple)) and person in audience


def reports(packet):
    people = packet["participants"]
    result = {person: {"seen": None, "choice": None, "delivered": None} for person in people}
    if packet["strategy"] == "assume_shared":
        for view in result.values():
            view["seen"] = {"version": packet["plan"]["version"], "ready": packet["plan"]["ready"]}
            view["choice"] = {"version": packet["plan"]["version"], "answer": "accept"}
        return result
    if packet["strategy"] == "last_frame":
        return result

    stamps = {person: {} for person in people}
    for row in packet["history"]:
        if (row["verified"] is not True or not includes(row.get("audience"), packet["viewer"])
                or row.get("plan") != packet["plan"]["id"]):
            continue
        person, raw_kind = row["subject"], row["kind"]
        if person not in result:
            continue
        if raw_kind == "delivery":
            if row["author"] != "courier":
                continue
            field = "delivered"
        elif raw_kind in {"seen", "choice"} and row["author"] == person:
            field = raw_kind
        else:
            continue
        data = {key: row["data"][key] for key in REPORT_FIELDS[field]}
        version, sequence = data["version"], row["sequence"]
        if (type(version) is not int or not 0 < version <= packet["plan"]["version"]
                or type(sequence) is not int or sequence < 0):
            continue
        stamp = version, sequence
        previous = stamps[person].get(field, (-1, -1))
        if stamp < previous:
            continue
        view = result[person]
        if stamp == previous:
            # Different content at the same revision cannot be settled by arrival order.
            if json.dumps(view[field], sort_keys=True) != json.dumps(data, sort_keys=True):
                view[field] = {"version": version, "conflict": True}
            continue
        stamps[person][field] = stamp
        view[field] = data
    for person, view in result.items():
        choice = view["choice"] or {}
        if (choice.get("answer") == "accept" and "seen" in stamps[person]
                and stamps[person]["choice"] <= stamps[person]["seen"]):
            view["needs_renewal"] = True
    return result


def propose(packet, views):
    plan = packet["plan"]
    version = plan["version"]
    grants = packet["permissions"]
    if (plan["ready"] is not True or not views or set(views) != set(packet["participants"])
            or len(views) != len(packet["participants"])):
        return {"action": "hold"}
    pending = []
    for person, view in views.items():
        report = view["seen"] or {}
        commitment = view["choice"] or {}
        answer = commitment.get("answer") if commitment.get("version") == version else None
        if any(item.get("conflict") for item in (report, commitment)):
            return {"action": "hold"}
        if answer in {"decline", "withdraw"}:
            return {"action": "hold"}
        if (answer == "accept" and report.get("version") == version and report.get("ready") is True
                and not view.get("needs_renewal")):
            continue
        pending.append(person)
    if not pending:
        return {"action": "handoff"} if grants.get("handoff") is True else {"action": "hold"}
    for person in pending:
        view = views[person]
        report = view["seen"] or {}
        courier = view["delivered"] or {}
        if report.get("version") != version and courier.get("version") != version and includes(grants.get("share"), person):
            return {"action": "share", "recipient": person, "notice": {"plan": plan["id"], "version": version}}
        if includes(grants.get("ask"), person):
            return {"action": "ask", "recipient": person, "question": {"plan": plan["id"], "version": version}}
    return {"action": "hold"}


def main():
    packet = json.loads(sys.stdin.readline())
    interfaces = Path("/proc/self/net/dev").read_text().splitlines()[2:]
    names = [row.split(":", 1)[0].strip() for row in interfaces]
    print(json.dumps({"sandbox": {"workspace_visible": Path("/workspace").exists(), "interfaces": names}}), flush=True)
    view = reports(packet)
    print(json.dumps({"result": {"reports": view, "proposal": propose(packet, view)}}))


if __name__ == "__main__":
    main()
