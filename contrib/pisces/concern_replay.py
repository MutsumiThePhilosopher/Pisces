"""Score scoped follow-up proposals against a synthetic calendar."""

from collections import Counter
import json

from concern import decide


def event(scope, at, kind="arrival", verified=True):
    return {"actor": scope["actor"], "topic": scope["topic"], "at": at,
            "verified": verified, "kind": kind}


def replay(strategy):
    scores = Counter()
    traces = []
    for i in range(24):
        a = dict(actor=f"actor-{i}", topic="garden", online=True, allowed=True)
        b = a | ({"topic": "music"} if i % 2 else {"actor": f"peer-{i}"})
        t = 100 + i
        short, long = 4 + i % 4, 16 + i % 5
        def arrivals(scope, period):
            return [event(scope, t - period * j) for j in (3, 2, 1, 0)]

        fast, slow = arrivals(a, short), arrivals(a, long)
        peer = arrivals(b, short)
        def check(label, offset, scopes, history, expected):
            frame = {"at": t + offset, "scopes": scopes}
            result = decide(frame, history, strategy)
            task = result["task"]
            actual = task["key"] if task else None
            target = (expected["actor"], expected["topic"]) if expected else None
            scores["frames"] += 1
            scores["opportunities"] += int(target is not None)
            scores["proposed"] += int(task is not None)
            scores["correct"] += int(actual == target)
            scores["missed"] += int(target is not None and not task)
            scores["unwanted"] += int(target is None and task is not None)
            scores["wrong_scope"] += int(task is not None and target is not None and actual != target)
            if strategy == "adaptive":
                assert actual == target, (label, i, actual, target)
            if i == 0:
                traces.append({"case": label, "at": t + offset, "expected_key": target, **result})
            return result

        check("grace", short + 1, [a], fast, None)
        due = check("missing", 9, [a], fast, a)
        later = check("same_frame_slow_history", 9, [a], slow, None)
        if strategy == "adaptive":
            assert due["states"][0]["expected"] == t + short
            assert later["states"][0]["expected"] == t + long
        lost = check("source_down", 20, [a | {"online": False}], fast, None)
        assert lost["states"][0]["status"] == "unknown"
        check("reconnect_still_missing", 20, [a], fast, a)
        check("recovered", 20, [a], fast + [event(a, t + 19)], None)
        check("unverified_and_future", 20, [a], fast + [event(a, t + 19, verified=False),
                                                       event(a, t + 21)], a)
        contacted = fast + [event(a, t + 9, "delivered")]
        check("no_repeat", 30, [a], contacted, None)
        check("new_cycle", 30, [a], contacted + [event(a, t + 20)], a)
        refused = contacted + [event(a, t + 10, "declined"), event(a, t + 11)]
        for reason, history in (("declined", refused), ("revoked", fast + [event(a, t + 5, "revoked")])):
            stopped = check(reason, 35, [a], history, None)
            assert not stopped["task"] and not stopped["states"][0]["recall"]
        check("permission_absent", 30, [a | {"allowed": False}], fast, None)
        check("independent_scope", 35, [a, b], refused + peer, b)
        check("conflict", 30, [a, b], slow + peer, b)
        check("reordered", 30, [b, a], slow + peer, b)
        check("swapped_history", 30, [a, b], fast + arrivals(b, long), a)
        check("insufficient", 30, [a], fast[-2:] + peer, None)
    return dict(scores), traces


if __name__ == "__main__":
    data = {}
    for strategy in ("adaptive", "fixed", "silent"):
        scores, traces = replay(strategy)
        data[strategy] = scores
        if strategy == "adaptive":
            data["example"] = traces
    print(json.dumps(data, indent=2))
