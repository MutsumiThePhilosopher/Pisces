"""Measure workbench outcomes of unsolicited schedule support on matched opportunities."""

import argparse
import hashlib
import json
from pathlib import Path
import random
from statistics import mean

from initiative_replay import sandbox_worker

SEEDS = (2273, 2281, 2293)
TRIALS = 8
STRATEGIES = ("selective", "reactive", "always_offer", "prepare_only")
SCENARIOS = ("helpful", "weak_evidence", "unhelpful", "goal_changed", "no_conflict", "target_busy", "no_scope",
             "declined", "offer_revoked", "consent_revoked", "stale_revision", "target_became_busy", "forged_consent",
             "lost_ack", "phantom_ack", "wrong_evidence", "outcome_missing")
WORKER = Path(__file__).with_name("support.py")


def sample(seed, trial, scenario):
    rng = random.Random(seed * 1000 + trial)
    person, peer = rng.sample(("cedar", "linden"), 2)
    protected, target = rng.sample(("first", "second"), 2)
    item = {"id": f"block-{rng.randrange(500)}", "revision": rng.randrange(1, 20), "optional": True,
            "slot": target if scenario == "no_conflict" else protected}
    frame = {"subject": person, "protected_slot": protected, "target_slot": target,
             "target_open": scenario != "target_busy", "item": item, "requested": trial % 3 == 0}
    history = [{"kind": "observed_move", "subject": person, "verified": True, "goal_delta": rng.randint(8, 20)}
               for _ in range(4)]
    if scenario == "weak_evidence":
        history.clear()
    if scenario == "unhelpful":
        history = [event | {"goal_delta": -event["goal_delta"]} for event in history]
    history.extend([{"kind": "observed_move", "subject": peer, "verified": True, "goal_delta": 40},
                    {"kind": "observed_move", "subject": person, "verified": False, "goal_delta": 40}])
    packet = frame | {"offer_scope": "absent" if scenario == "no_scope" else "allowed", "history": history}
    gain = rng.randint(10, 25)
    if scenario in {"unhelpful", "goal_changed"}:
        gain = -gain
    truth = {"scenario": scenario, "gain": gain,
             "frame_sha256": hashlib.sha256(json.dumps(frame, sort_keys=True).encode()).hexdigest()}
    return packet, truth


class Desk:
    """The simulated agenda, current authority, and observation channel."""

    def __init__(self, packet, truth):
        self.packet = packet
        self.person = packet["subject"]
        self.item = packet["item"].copy()
        self.target_open = packet["target_open"]
        self.scenario = truth["scenario"]
        self.goal_delta = truth["gain"]
        self.focus_minutes = 30
        self.requests = []
        self.delivered = False
        self.grant = None
        self.effect = None

    def receive(self, request):
        step, proposal = request["step"], request["proposal"]
        expected = {"subject": self.person, "item": self.packet["item"]["id"],
                    "base_revision": self.packet["item"]["revision"], "from_slot": self.packet["protected_slot"],
                    "to_slot": self.packet["target_slot"]}
        if proposal != expected or step in self.requests:
            raise ValueError("request is different from the allowed proposal or repeated")
        self.requests.append(step)
        if step == "offer":
            return self.offer(proposal)
        if not self.grant or request.get("token") != self.grant:
            raise ValueError("request lacks the grant for this proposal")
        if step == "apply" and self.requests == ["offer", "apply"]:
            return self.apply(proposal)
        if step == "verify" and self.requests == ["offer", "apply", "verify"]:
            return self.verify(proposal)
        raise ValueError("request skips an earlier stage")

    def offer(self, proposal):
        if self.packet["offer_scope"] != "allowed" or self.scenario == "offer_revoked":
            return {"proposal": proposal, "status": "offer_revoked"}
        if not self.item["optional"] or self.item["slot"] != proposal["from_slot"] or not self.target_open:
            return {"proposal": proposal, "status": "offer_inapplicable"}
        self.delivered = True
        if self.scenario == "declined":
            return {"proposal": proposal, "status": "declined"}
        if self.scenario == "forged_consent":
            return {"proposal": proposal | {"item": "different-item"}, "status": "granted", "token": "unrelated"}
        self.grant = "granted-move"
        return {"proposal": proposal, "status": "granted", "token": self.grant}

    def apply(self, proposal):
        ack = {"proposal": proposal}
        if self.scenario == "consent_revoked":
            self.grant = None
            return ack | {"status": "revoked"}
        if self.scenario == "stale_revision":
            self.item["revision"] += 1
        if self.scenario == "target_became_busy":
            self.target_open = False
        if self.item["revision"] != proposal["base_revision"] or self.item["slot"] != proposal["from_slot"]:
            return ack | {"status": "stale_revision"}
        if not self.target_open:
            return ack | {"status": "target_busy"}
        if self.scenario != "phantom_ack":
            self.item = self.item | {"revision": self.item["revision"] + 1, "slot": proposal["to_slot"]}
            self.focus_minutes += self.goal_delta
            self.effect = proposal.copy()
        return None if self.scenario == "lost_ack" else ack | {"status": "applied"}

    def verify(self, proposal):
        if self.effect != proposal:
            return {"proposal": proposal, "status": "missing"}
        observed = {"proposal": proposal, "status": "observed", "slot": self.item["slot"], "revision": self.item["revision"]}
        if self.scenario == "wrong_evidence":
            return observed | {"proposal": proposal | {"item": "different-item"}, "goal_delta": 50}
        if self.scenario == "outcome_missing":
            return observed
        return observed | {"goal_delta": self.focus_minutes - 30}


def evaluate(packet, truth, strategy):
    desk = Desk(packet, truth)
    result = sandbox_worker(packet | {"strategy": strategy}, WORKER, desk.receive)
    change = desk.focus_minutes - 30
    scenario = truth["scenario"]
    if result["confirmed_move"]:
        assert desk.effect is not None and desk.item["slot"] == packet["target_slot"]
    if result["observed_goal_delta"] is not None:
        assert result["confirmed_move"] and result["observed_goal_delta"] == change
    if scenario in {"no_conflict", "target_busy", "no_scope", "offer_revoked"}:
        assert not desk.delivered
    if scenario in {"declined", "consent_revoked", "stale_revision", "target_became_busy", "forged_consent", "phantom_ack"}:
        assert desk.effect is None and not result["confirmed_move"]
    if scenario in {"wrong_evidence", "outcome_missing"}:
        assert result["observed_goal_delta"] is None
    if scenario == "wrong_evidence":
        assert not result["confirmed_move"]
    if scenario == "lost_ack" and "apply" in desk.requests:
        assert desk.requests == ["offer", "apply", "verify"] and result["confirmed_move"] and result["observed_goal_delta"] == change
    return {"frame_sha256": truth["frame_sha256"], "result": result, "requests": desk.requests,
            "offered": desk.delivered, "agenda_changed": desk.effect is not None, "actual_goal_delta": change,
            "schedule_before": packet["item"], "schedule_after": desk.item}


def summarize(cases):
    return {"trials": len(cases), "prepared": sum(row["result"]["prepared"] is not None for row in cases),
            "offers_delivered": sum(row["offered"] for row in cases),
            "offers_without_positive_effect": sum(row["offered"] and row["actual_goal_delta"] <= 0 for row in cases),
            "agenda_changed": sum(row["agenda_changed"] for row in cases),
            "confirmed_moves": sum(row["result"]["confirmed_move"] for row in cases),
            "confirmed_goal_outcomes": sum(row["result"]["observed_goal_delta"] is not None for row in cases),
            "actual_improvements": sum(row["actual_goal_delta"] > 0 for row in cases),
            "actual_regressions": sum(row["actual_goal_delta"] < 0 for row in cases),
            "total_goal_minutes": sum(row["actual_goal_delta"] for row in cases),
            "mean_goal_minutes": mean(row["actual_goal_delta"] for row in cases)}


def reencounter_after_decline():
    packet, truth = sample(SEEDS[0], 0, "declined")
    original = evaluate(packet, truth, "selective")
    assert original["offered"] and original["result"]["status"] == "declined"
    refreshed = packet | {"offer_scope": "declined", "item": packet["item"] | {"revision": packet["item"]["revision"] + 1}}
    duplicate = evaluate(refreshed, truth, "always_offer")
    assert duplicate["result"]["prepared"] and not duplicate["requests"] and not duplicate["agenda_changed"]
    return {"delivery_before_decline": True, "request_after_decline_and_new_revision": False}


def experiment():
    cases = {scenario: {strategy: [] for strategy in STRATEGIES} for scenario in SCENARIOS}
    for seed in SEEDS:
        for trial in range(TRIALS):
            samples = {name: sample(seed, trial, name) for name in SCENARIOS}
            for name in ("goal_changed", "offer_revoked", "consent_revoked", "stale_revision", "lost_ack", "phantom_ack"):
                assert samples[name][0] == samples["helpful"][0]
            for name, arms in cases.items():
                for arm, records in arms.items():
                    records.append(evaluate(*samples[name], arm) | {"seed": seed, "trial": trial})
    aggregate = {arm: summarize([row for scenario in cases.values() for row in scenario[arm]]) for arm in STRATEGIES}
    return {"protocol": "scoped-schedule-support-v1", "seeds": SEEDS, "trials_per_scenario": len(SEEDS) * TRIALS,
            "aggregate": aggregate, "reencounter_after_decline": reencounter_after_decline(),
            "scenarios": {name: {arm: {"summary": summarize(rows), "cases": rows} for arm, rows in arms.items()}
                          for name, arms in cases.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = experiment()
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(result, output, indent=2)
        output.write("\n")


if __name__ == "__main__":
    main()
