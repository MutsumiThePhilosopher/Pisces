"""Paired offline clicks on a layout excluded from the noise investigation."""
import json

from practice_browser import run


def compare():
    results = {}
    for name, floor in (("original", 0.), ("filtered", .01)):
        trials = run(relative_floor=floor, layout=21877)
        rows = [row for trial in trials.values() for row in trial["held_out"]]
        results[name] = dict(floor=floor, clicks=sum(row["chosen"] is not None for row in rows),
                             changed=sum(row["changed"] is True for row in rows),
                             correct=sum(row["chosen"] == row["target"] for row in rows),
                             families={key: dict(trace={n:{arm: score["correct"] for arm, score in arms.items()}
                                                        for n, arms in trial["trace"].items()},
                                                 held_out=trial["held_out"]) for key, trial in trials.items()})
    return results


if __name__ == "__main__":
    print(json.dumps(compare(), indent=2))
