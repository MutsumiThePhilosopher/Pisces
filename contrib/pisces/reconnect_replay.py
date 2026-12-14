"""Compare replaying only a final batch with retaining a scoped coordinator view."""

from itertools import permutations
import json
from pathlib import Path
import tempfile

from perspective import propose, reports
from perspective_inbox import reconnect
from perspective_replay import Arbiter, fixture, envelope


def replay():
    result = {}
    with tempfile.TemporaryDirectory() as directory:
        for case in ("mutual", "withdraw", "tie", "renew", "private", "revoked"):
            rows = []
            for n, order in enumerate(permutations(range(3))):
                scenario = {"private":"unseen_withdrawal","revoked":"revoked_handoff"}.get(case,"mutual")
                frame, hidden = fixture(2081, n, scenario)
                initial = frame.pop("history")
                who = hidden["second"]
                def choice(seq, answer):
                    return envelope("choice", who, who, seq, dict(version=2,answer=answer)) | {"plan":frame["plan"]["id"]}
                late = []
                if case in ("withdraw", "tie", "renew"):
                    late.append(choice(2 if case=="tie" else 3, "withdraw"))
                    if case == "renew":
                        late.append(choice(4, "accept"))
                    else:
                        hidden["accepted"].remove(who)
                batches = [initial[:2], initial[2:], late]
                path = Path(directory)/f"{case}-{n}"
                for i in order:
                    reconnect(path, frame, batches[i])
                # A delayed full retransmission carries both original acceptances.
                packet = dict(frame, history=initial, strategy="tracked")
                old = propose(packet, reports(packet))
                new = reconnect(path, frame, initial)
                def score(proposal):
                    return [proposal["action"], Arbiter(frame, hidden).settle(proposal)["status"]]
                rows.append(dict(order=list(order), final_only=score(old), retained=score(new)))
            result[case] = rows
    return result


if __name__ == "__main__":
    print(json.dumps(replay(), indent=2))
