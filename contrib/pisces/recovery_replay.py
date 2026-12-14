"""Replay an interrupted stream followed by a claimed full refresh."""
import json
from pathlib import Path
import tempfile

from perspective_inbox import reconnect
from perspective_replay import envelope, fixture


def replay():
    result = {}
    with tempfile.TemporaryDirectory() as root:
        for case in ("empty", "one_party", "old", "tie", "withdrawn", "renewed", "unchanged"):
            frame, hidden = fixture(2081, 0, "mutual")
            history = frame.pop("history")
            path = Path(root)/case
            who = hidden["second"]

            def choice(seq, answer):
                return envelope("choice", who, who, seq, dict(version=2, answer=answer)) | {
                    "plan": frame["plan"]["id"]}

            withdrawal = choice(2 if case == "tie" else 3, "withdraw")

            def interrupt():
                if case not in ("empty", "one_party", "unchanged"):
                    yield withdrawal
                raise ConnectionError

            start = reconnect(path, frame, history)
            try:
                reconnect(path, frame, interrupt())
            except ConnectionError:
                pass
            blocked = reconnect(path, frame, [])
            refresh = {
                "empty": [],
                "one_party": [r for r in history if r["subject"] != who],
                "withdrawn": history+[withdrawal],
                "renewed": history+[withdrawal, choice(4, "accept")],
            }.get(case, history)
            recovered = reconnect(path, frame, refresh, resync=True)
            later = reconnect(path, frame, history)
            result[case] = [r["action"] for r in (start, blocked, recovered, later)]
    return result


if __name__ == "__main__":
    print(json.dumps(replay(), indent=2))
