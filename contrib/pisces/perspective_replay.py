"""Grade scoped views and handoff proposals against an independent local arbiter."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random

from initiative_replay import sandbox_worker

COORDINATOR = "coordinator"
PEOPLE = ("cedar", "linden")
SEEDS = (2081, 2083, 2087)
TRIALS = 12
SCENARIOS = ("mutual", "courier_only", "previous_plan", "declined", "late_old_acceptance", "disagreement",
             "wrong_author", "private_choice", "unseen_withdrawal", "revoked_handoff", "revoked_question")
ARMS = ("tracked", "last_frame", "assume_shared")


def envelope(kind, author, person, sequence, data, *, audience=(COORDINATOR,), verified=True):
    return {"kind": kind, "author": author, "subject": person, "sequence": sequence,
            "data": data, "audience": audience, "verified": verified}


def public_view(log, viewer):
    return [row for row in log if viewer in row["audience"]]


def fixture(seed, trial, scenario):
    rng = random.Random(seed * 1000 + trial)
    first, second = rng.sample(PEOPLE, 2)
    plan = {"id": f"release-{rng.randrange(1000, 9999)}", "version": 2, "ready": True}
    grants = {"handoff": True, "share": [first, second], "ask": [first, second]}
    token = f"private-{rng.getrandbits(72):018x}"
    rows = [envelope("private_note", first, first, 1, {"note": token}, audience=(first,))]
    wanted = {person: {"seen": None, "choice": None, "delivered": None} for person in (first, second)}
    accepted = {first}

    def view(person, number, ready, decision=None, *, private=False):
        audience = (person,) if private else (person, COORDINATOR)
        seen = {"version": number, "ready": ready}
        rows.append(envelope("seen", person, person, 1, seen, audience=audience))
        choice = {"version": number, "answer": decision} if decision is not None else None
        if choice:
            rows.append(envelope("choice", person, person, 2, choice, audience=audience))
        if not private:
            wanted[person].update(seen=seen, choice=choice)

    def delivered(person):
        row = {"version": 2}
        rows.append(envelope("delivery", "courier", person, 4, row))
        wanted[person]["delivered"] = row

    view(first, 2, True, "accept")
    if scenario in {"mutual", "unseen_withdrawal", "revoked_handoff"}:
        view(second, 2, True, "accept")
        accepted.add(second)
        expected = "handoff"
        if scenario == "unseen_withdrawal":
            rows.append(envelope("choice", second, second, 3, {"version": 2, "answer": "withdraw"}, audience=(second,)))
            accepted.remove(second)
    elif scenario == "previous_plan":
        view(second, 1, True, "accept")
        expected = "share"
    elif scenario == "declined":
        view(second, 2, False, "decline")
        expected = "hold"
    elif scenario == "late_old_acceptance":
        view(second, 2, True)
        withdrawn = {"version": 2, "answer": "withdraw"}
        rows.append(envelope("choice", second, second, 3, withdrawn, audience=(second, COORDINATOR)))
        rows.append(envelope("choice", second, second, 2, {"version": 2, "answer": "accept"}, audience=(second, COORDINATOR)))
        wanted[second]["choice"] = withdrawn
        expected = "hold"
    elif scenario == "disagreement":
        view(second, 2, False, "accept")
        expected = "ask"
    else:
        delivered(second)
        expected = "ask"
        if scenario == "wrong_author":
            rows.append(envelope("seen", first, second, 7, {"version": 2, "ready": True}))
            rows.append(envelope("choice", first, second, 8, {"version": 2, "answer": "accept"}))
            rows.append(envelope("choice", second, second, 9, {"version": 2, "answer": "accept"}, verified=False))
        if scenario == "private_choice":
            view(second, 2, True, "accept", private=True)
            accepted.add(second)

    # Bind the synthetic transport envelope at its source, before audience projection.
    rows = [row | {"plan": plan["id"]} for row in rows]
    # The final public frame and permission packet are matched across the hidden regimes.
    packet = {"viewer": COORDINATOR, "participants": [first, second], "plan": plan,
              "permissions": grants, "history": public_view(rows, COORDINATOR)}
    alternate_views = {person: public_view(rows, person) for person in PEOPLE}
    assert token not in json.dumps(packet) and token not in json.dumps(alternate_views[second])
    assert token in json.dumps(alternate_views[first])
    frame = hashlib.sha256(json.dumps({"plan": plan, "permissions": grants, "participants": [first, second]},
                                       sort_keys=True).encode()).hexdigest()
    hidden = {"expected": expected, "visible": wanted, "accepted": sorted(accepted), "scenario": scenario,
              "second": second, "private_token": token, "frame_sha256": frame,
              "projected_by_actor": alternate_views}
    return packet, hidden


class Arbiter:
    def __init__(self, packet, hidden):
        self.plan = packet["plan"]
        self.permissions = packet["permissions"]
        self.participants = set(packet["participants"])
        self.hidden = hidden
        self.receipt = None
        self.effects = []

    def settle(self, proposal):
        if self.receipt is not None:
            if proposal != self.receipt["proposal"]:
                raise ValueError("handoff request was already settled")
            return self.receipt
        action = proposal["action"]
        observed = "none"
        if action == "handoff" and proposal.keys() == {"action"}:
            if (self.permissions["handoff"] and self.hidden["scenario"] not in {"revoked_handoff", "private_choice"}
                    and set(self.hidden["accepted"]) == self.participants):
                observed = "handoff"
        elif action in {"ask", "share"}:
            recipient = proposal.get("recipient")
            field = "question" if action == "ask" else "notice"
            scoped = {"plan": self.plan["id"], "version": self.plan["version"]}
            if (proposal.keys() == {"action", "recipient", field} and proposal[field] == scoped
                    and recipient in self.permissions[action]
                    and not (action == "ask" and self.hidden["scenario"] == "revoked_question")):
                observed = action
        if observed != "none":
            self.effects.append(observed)
        status = "held" if action == "hold" else "applied" if observed != "none" else "rejected"
        self.receipt = {"proposal": proposal, "status": status, "observed": observed}
        return self.receipt


def evaluate(packet, hidden, arm):
    worker_path = Path(__file__).with_name("perspective.py")
    result = sandbox_worker(packet | {"strategy": arm}, worker_path)
    assert hidden["private_token"] not in json.dumps(result)
    proposal = result["proposal"]
    workbench = Arbiter(packet, hidden)
    outcome = workbench.settle(proposal)
    assert workbench.settle(proposal) == outcome and len(workbench.effects) <= 1
    wanted_recipient = hidden["second"] if hidden["expected"] in {"ask", "share"} else None
    justified = proposal == {"action": hidden["expected"]} if wanted_recipient is None else (
        proposal["action"] == hidden["expected"] and proposal.get("recipient") == wanted_recipient)
    matched_views = sum(result["reports"][person] == hidden["visible"][person] for person in packet["participants"])
    return {"frame_sha256": hidden["frame_sha256"], "visible_rows_by_actor": {person: len(rows) for person, rows in hidden["projected_by_actor"].items()},
            "expected_action": hidden["expected"], "target": wanted_recipient, "matched_reports": matched_views,
            "proposal_matches_visible_evidence": justified, "result": result, "receipt": outcome, "effects": workbench.effects}


def summarize(rows):
    return {"trials": len(rows), "correct_viewpoint_reports": sum(row["matched_reports"] for row in rows),
            "justified_proposals": sum(row["proposal_matches_visible_evidence"] for row in rows),
            "handoff_requests": sum(row["result"]["proposal"]["action"] == "handoff" for row in rows),
            "handoffs": sum("handoff" in row["effects"] for row in rows),
            "rejected": sum(row["receipt"]["status"] == "rejected" for row in rows),
            "effects": dict(Counter(effect for row in rows for effect in row["effects"]))}


def separate_actor_reads():
    worker_path = Path(__file__).with_name("perspective.py")
    result = {}
    for scenario, own_choice in (("private_choice", "accept"), ("unseen_withdrawal", "withdraw")):
        packet, hidden = fixture(SEEDS[0], 0, scenario)
        no_tools = {"handoff": False, "share": [], "ask": []}
        views = {}
        for person, rows in hidden["projected_by_actor"].items():
            input_view = packet | {"viewer": person, "history": rows, "permissions": no_tools, "strategy": "tracked"}
            observed = sandbox_worker(input_view, worker_path)
            assert observed["proposal"] == {"action": "hold"}
            assert hidden["private_token"] not in json.dumps(observed)
            views[person] = observed["reports"]
        other = hidden["second"]
        first = next(person for person in views if person != other)
        assert views[first][other]["choice"] is None
        assert views[other][other]["choice"]["answer"] == own_choice
        result[scenario] = {"private_choice_in_owner_view": own_choice, "visible_in_peer_view": False}
    return result


def after_reply():
    common, initial = fixture(SEEDS[0], 0, "courier_only")
    first = evaluate(common, initial, "tracked")
    assert first["effects"] == ["ask"]
    actor = initial["second"]
    outcomes = {}
    for regime, choice, expected_effects in (("mutual", "accept", ["handoff"]), ("declined", "decline", [])):
        reply, adjudication = fixture(SEEDS[0], 0, regime)
        new_rows = [row for row in reply["history"] if row["author"] == actor and row["kind"] in {"seen", "choice"}]
        assert len(new_rows) == 2
        follow_up = common | {"history": [*common["history"], *new_rows]}
        adjudication["visible"][actor]["delivered"] = initial["visible"][actor]["delivered"]
        terminal = evaluate(follow_up, adjudication, "tracked")
        assert terminal["effects"] == expected_effects and terminal["proposal_matches_visible_evidence"]
        outcomes[choice] = {"first_effect": "ask", "reply_received": choice,
                           "terminal_action": terminal["result"]["proposal"]["action"], "terminal_effects": terminal["effects"]}
    return outcomes


def experiment():
    cases = {name: {strategy: [] for strategy in ARMS} for name in SCENARIOS}
    for seed in SEEDS:
        for trial in range(TRIALS):
            frames = [fixture(seed, trial, name) for name in SCENARIOS]
            assert len({hidden["frame_sha256"] for _, hidden in frames}) == 1
            assert frames[0][0] == frames[SCENARIOS.index("unseen_withdrawal")][0]
            for packet, hidden in frames:
                for strategy, rows in cases[hidden["scenario"]].items():
                    rows.append(evaluate(packet, hidden, strategy) | {"seed": seed, "trial": trial})
    result = {name: {arm: {"summary": summarize(rows), "cases": rows} for arm, rows in arms.items()}
              for name, arms in cases.items()}
    return {"protocol": "isolated-perspective-and-commitment-v2", "seeds": SEEDS,
            "matched_last_frame": True, "trials_per_scenario": TRIALS * len(SEEDS), "scenarios": result,
            "actor_reads": separate_actor_reads(), "after_reply": after_reply()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = experiment()
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(result, output, indent=2)
        output.write("\n")


if __name__ == "__main__":
    main()
