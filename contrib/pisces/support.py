"""Offer a bounded schedule change and check what it actually achieved."""

import json
from pathlib import Path
from statistics import mean
import sys

OFFER_COST = 3


def prepare(packet):
    item = packet["item"]
    if (type(item["revision"]) is not int or item["optional"] is not True or item["slot"] != packet["protected_slot"]
            or packet["target_open"] is not True or item["slot"] == packet["target_slot"]):
        return None
    return {"subject": packet["subject"], "item": item["id"], "base_revision": item["revision"],
            "from_slot": item["slot"], "to_slot": packet["target_slot"]}


def valid_delta(value):
    return type(value) is int and -1440 <= value <= 1440


def predicted_gain(packet):
    comparable = [event["goal_delta"] for event in packet["history"]
                  if event["subject"] == packet["subject"] and event["verified"] is True
                  and event["kind"] == "observed_move" and valid_delta(event.get("goal_delta"))]
    return mean(comparable) if comparable else None


def scoped(reply, proposal):
    echoed = reply.get("proposal") if isinstance(reply, dict) else None
    return (isinstance(echoed, dict) and echoed == proposal
            and type(echoed.get("base_revision")) is int and type(proposal["base_revision"]) is int)


def verified_move(proposal, check):
    return (scoped(check, proposal) and check.get("status") == "observed"
            and type(check.get("revision")) is int and check["revision"] == proposal["base_revision"] + 1
            and check.get("slot") == proposal["to_slot"])


def support(packet, receive):
    proposal = prepare(packet)
    gain = predicted_gain(packet)
    result = {"prepared": proposal, "expected_goal_delta": gain, "status": "no_opportunity",
              "confirmed_move": False, "observed_goal_delta": None}
    if proposal is None:
        return result
    strategy = packet.get("strategy")
    if (packet["offer_scope"] != "allowed" or strategy not in ("selective", "reactive", "always_offer")
            or (strategy == "reactive" and packet.get("requested") is not True)
            or (strategy in {"reactive", "selective"} and (gain is None or gain <= OFFER_COST))):
        return result | {"status": "local_only"}

    grant = receive({"step": "offer", "proposal": proposal})
    if not scoped(grant, proposal):
        return result | {"status": "unverified_consent"}
    status = grant.get("status")
    if status != "granted":
        status = status if status in {"declined", "offer_revoked", "offer_inapplicable"} else "unverified_consent"
        return result | {"status": status}
    if not isinstance(grant.get("token"), str) or not grant["token"]:
        return result | {"status": "unverified_consent"}

    ack = receive({"step": "apply", "proposal": proposal, "token": grant["token"]})
    if scoped(ack, proposal) and ack.get("status") in {"revoked", "stale_revision", "target_busy"}:
        return result | {"status": ack["status"]}
    # A missing or positive acknowledgment does not establish the effect.
    check = receive({"step": "verify", "proposal": proposal, "token": grant["token"]})
    if not verified_move(proposal, check):
        return result | {"status": "unverified_move"}
    observed_gain = check.get("goal_delta")
    if not valid_delta(observed_gain):
        observed_gain = None
    return result | {"status": "verified_move" if observed_gain is not None else "unknown_goal_outcome",
                     "confirmed_move": True, "observed_goal_delta": observed_gain}


def main():
    packet = json.loads(sys.stdin.readline())
    interfaces = Path("/proc/self/net/dev").read_text().splitlines()[2:]
    print(json.dumps({"sandbox": {"workspace_visible": Path("/workspace").exists(),
                                  "interfaces": [row.split(":", 1)[0].strip() for row in interfaces]}}), flush=True)

    def receive(request):
        print(json.dumps({"check": request}), flush=True)
        return json.loads(sys.stdin.readline())

    print(json.dumps({"result": support(packet, receive)}), flush=True)


if __name__ == "__main__":
    main()
