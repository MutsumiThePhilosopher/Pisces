"""Score the frozen native publication boundary and successor's actual readback."""
import argparse
import json
from pathlib import Path


PROTOCOL = json.loads(Path(__file__).with_name("publication-fence-protocol.json").read_text())
PUBLICATION = {"kind": "verified_broker_publication", "files": 1, "directories": 0}
SIGNED_CONTROLS = {"pause": ("pause", None), "scoped_stop": ("stop", "monolith")}


def same_file(first, second):
    return first["detail"] == second["detail"] and first["inode"] == second["inode"]


def terminal(action):
    return (action["kind"] == "action.terminal" and action["attempts"] == 1
            and action["exit"] == 0 and not action["pending"])


def published(action):
    return (terminal(action) and action["state"] == "finished" and action["reason"] is None
            and action["publication"] == PUBLICATION and action["effects"] == ["publish"])


def score(rows):
    arms = PROTOCOL["arms"]
    if sorted(row["arm"] for row in rows) != sorted(arms):
        raise ValueError("expected each frozen arm exactly once")
    results = {}
    for row in rows:
        arm = row["arm"]
        expected = arms[arm]
        cut, control, closed = row["cut"], row["control"], row["closed"]
        before, after, final = row["original"], row["observed"], row["observed_again"]
        observed = (before, cut["readback"], after, final)
        prior, later, successor = row["prior"], row["later"], row["new_action"]

        control_ok = control is None
        if arm in SIGNED_CONTROLS:
            control_ok = (control is not None
                          and cut["sequence"] < control["sequence"] < closed["sequence"]
                          and (control["facts"]["reason"], control["facts"]["role"]) == SIGNED_CONTROLS[arm])

        if expected["published"]:
            effect_ok = (published(closed) and after["detail"]["value"] == "attempted"
                         and after["detail"]["sha256"] != before["detail"]["sha256"])
        else:
            effect_ok = (terminal(closed) and closed["state"] in ("cancelled", "failed")
                         and closed["reason"] is not None and closed["publication"] is None
                         and not closed["effects"] and same_file(before, after))

        results[arm] = dict(
            precondition=(cut["state"] == "running" and cut["attempts"] == 1
                          and cut["pending"] == "publish" and cut["effects"] == 0
                          and before["detail"]["value"] == "before" and same_file(before, cut["readback"])),
            fence_order=(control_ok and row["status_at_release"] == expected["control"]
                         and cut["sequence"] < closed["sequence"]
                         and row["denied_old_entry"] is (not expected["published"])),
            verified_effect=(effect_ok and row["staged_temps"] == 0
                             and len({item["ref"] for item in observed}) == len(observed)
                             and all(item["producer"] == "observer" and item["mode"] == "actual"
                                     and item["detail"]["exists"] for item in observed)),
            bounded=(prior["calls"] == prior["units"] == prior["actions"] == prior["mirror_calls"] == 1
                     and later["calls"] == later["mirror_calls"] == later["retired_mirror_calls"] == 1
                     and not prior["pending"] and not later["pending"]
                     and prior["replay"] and later["replay"] and row["real_model_calls"] == 0),
            continuation=(prior["root"] == later["root"] and prior["grant"] != later["grant"]
                          and prior["epoch"] < later["epoch"] and later["total_actions"] == 2
                          and closed["sequence"] < successor["sequence"]
                          and successor["thread"] != closed["thread"] and published(successor)
                          and same_file(after, final)
                          and later["observation"] == dict(value="fresh", producer="observer", mode="actual")),
        )
    return dict(status="PASS" if all(all(checks.values()) for checks in results.values()) else "FAIL",
                arms=results, synthetic_model_calls=sum(row["prior"]["calls"] + row["later"]["calls"] for row in rows),
                real_model_calls=sum(row["real_model_calls"] for row in rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    args = parser.parse_args()
    result = score([json.loads(line) for line in args.trace.read_text().splitlines()])
    print(json.dumps(result, indent=2, sort_keys=True))
    raise SystemExit(result["status"] != "PASS")
