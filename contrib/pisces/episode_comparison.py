"""Compare one idle anchor, an exact uniform draw and an identity-free count."""

from contextlib import closing
import json
from statistics import mean
from unittest.mock import patch

from autobiography import episodes, report_after_check
from ledger import Ledger
from prediction import FOUND
from prediction_replay import NOW
from test_forecast_inquiry import append_checks
from test_memory_link import propose


def freeze(history):
    db = Ledger(":memory:")
    with closing(db.db):
        for i, found in enumerate(history, 1):
            with patch("time.time", return_value=NOW+i):
                append_checks(db, i, [found])
        now = NOW+len(history)+1
        past = list(episodes(db))
        candidate = propose(db, now)
        memory = candidate["recollection"]
        anchor = memory["refs"][0]
        samples = []
        for episode in past:
            report = report_after_check(db, episode["id"], episode["expectation"], episode["subject"], now)
            samples.append(dict(item=episode["expectation"], found=int(episode["observed"] == FOUND),
                                report=report[0] if report else None))
            if episode["id"] == anchor:
                index = len(samples)-1
        receipt = db.settle(candidate["id"], now)
        if (receipt["status"] != "applied" or list(episodes(db)) != past
                or len(db.status()["effects"]) != len(history)):
            raise RuntimeError("idle replay changed history or did not settle")
        return dict(samples=samples, index=index, action=receipt["action"],
                    observed=memory.get("observed_at_check"), report=memory.get("review", [None, None])[1])


def compare(frozen, target, next_found):
    samples = frozen["samples"]
    selected = samples[frozen["index"]]

    def score(draws):
        # Average the losses of individual draws, not the loss of their mean.
        return dict(retrieved=mean(int(item == target) for item, _ in draws),
                    brier=round(mean((p-next_found)**2 for _, p in draws), 6))

    def single(row):
        return (row["item"] if row["report"] else None, (1+row["found"])/3)

    last_report = next((row["item"] for row in samples if row["report"]), None)
    frequency = (1+sum(row["found"] for row in samples))/(2+len(samples))
    anchor_key = selected["item"] if frozen["report"] == selected["report"] and frozen["report"] else None
    return dict(ranked=score([(anchor_key, single(selected)[1])]),
                latest=score([single(samples[0])]),
                uniform=score([single(row) for row in samples]),
                count=score([(None, frequency)]), indexed_count=score([(last_report, frequency)]))


def study():
    results = {}
    for name, history in (("early", "00111111"), ("recent", "11111100"),
                          ("frequent", "11000000"), ("mixed", "01010101")):
        frozen = freeze([int(bit) for bit in history])
        target = f"source-expectation-{history.rindex('0')+1}"
        results[name] = dict(history=history, target=target, anchor=frozen["samples"][frozen["index"]],
                             original=frozen["observed"], later=frozen["report"], action=frozen["action"],
                             missing=compare(frozen, target, 0), found=compare(frozen, target, 1))
    return results


if __name__ == "__main__":
    print(json.dumps(study(), indent=2))
