"""Independently score stage receipts and native readbacks, without filesystem access."""
import argparse
from hashlib import sha256
import json
from pathlib import Path


def score(trace):
    rows = [json.loads(line) for line in trace.read_text().splitlines()]
    if len(rows) != 2 or {r["case"] for r in rows} != {"publication", "failed"}:
        raise ValueError("expected both frozen publication traces")
    by_case = {row["case"]:row for row in rows}
    positive, negative = by_case["publication"], by_case["failed"]
    action = positive["action"]
    before, immediate, same, changed = positive["observations"]
    failures = []

    def check(condition, label):
        if not condition:
            failures.append(label)

    paths = action["paths"]
    effect, = [row for row in action["effects"] if row["operation"] == "publish"]
    digest = sha256(json.dumps(paths,sort_keys=True,separators=(",",":")).encode()).hexdigest()
    check(action["state"]=="finished" and action["attempts"]==1 and action["rc"]==0
          and len(paths)==len({row["path"] for row in paths})==3
          and sum(row["after"]=="directory" for row in paths)==1
          and any(row["before"]==before["detail"]["sha256"] and row["after"]==immediate["detail"]["sha256"] for row in paths)
          and effect["intent"]==effect["receipt"]==digest, "invalid signed publication material")
    check([item["detail"]["value"] for item in (before, immediate, same, changed)]
          == ["before", "action-value", "action-value", "operator-value"]
          and immediate["detail"]["sha256"]==same["detail"]["sha256"]!=changed["detail"]["sha256"]
          and immediate["inode"]!=same["inode"]
          and len({item["ref"] for item in (before, immediate, same, changed)})==4
          and all(item["producer"]=="observer" and item["mode"]=="actual"
                  and item["branch"]==positive["root"] and item["causal_refs"]==[positive["root"]]
                  for item in (before, immediate, same, changed))
          and positive["readback_links"]==[None]*4, "readback alone was treated as action origin, or control missing")
    expected = dict(kind="verified_broker_publication", files=2, directories=1)
    check(len(positive["projections"])==3 and all(
          row["operation"]==dict(state="finished", receipt=action["journal"],
                                effect=dict(attribution="unbound"), publication=expected)
          and action["journal"] in row["source_refs"] for row in positive["projections"]),
          "current H02 lacked the exact bounded historical publication")
    generation = positive["generation"]
    check(positive["after_revocation"] is None and generation["new"]>generation["old"]
          and generation["present"] is None and generation["calls"]==0 and generation["replay"],
          "publication crossed revocation or a new owner boundary")
    shape=positive["shape_controls"]
    check(set(shape)=={"missing","duplicate","different_digest","pending","partial","missing_terminal"}
          and all(value is None for value in shape.values()), "incomplete or mismatched publication was attributed")
    check(negative["state"]=="failed" and negative["rc"]==7 and negative["attempts"]==1
          and negative["before"]["detail"]==negative["after"]["detail"]
          and negative["after"]["detail"]["value"]=="before"
          and not negative["published"] and negative["no_pending"]
          and not (negative["projected"] or {}).get("publication"), "failed staged write became a live publication")
    check(all(row["signed_replay_matches"] and row["local_calls"]==1 and row["external_model_calls"]==0
              for row in rows), "replay, dispatch count, or provider boundary failed")
    return dict(status="FAIL" if failures else "PASS", failures=failures,
                positive_projection_count=sum(bool((row["operation"] or {}).get("publication"))
                                              for row in positive["projections"]),
                verified_files=2 if positive["projections"][0]["operation"].get("publication")==expected else 0,
                readbacks_attributed_to_action=sum(link is not None for link in positive["readback_links"]),
                source_replay=all(row["signed_replay_matches"] for row in rows),
                fixture_calls=sum(row["local_calls"] for row in rows), real_model_calls=0)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    args=parser.parse_args()
    result=score(args.trace)
    print(json.dumps(result, indent=2, sort_keys=True))
    raise SystemExit(result["status"]!="PASS")
