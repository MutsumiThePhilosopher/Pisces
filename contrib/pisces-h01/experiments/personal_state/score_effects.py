"""Read secondary legacy native effect traces after execution."""
import argparse
import json
from pathlib import Path


def rows(directory, name):
    return [json.loads(line) for line in (directory / (name + ".jsonl")).read_text().splitlines()]


def score(directory):
    inquiry = {r["mode"]: r for r in rows(directory, "inquiry")}
    opportunities = ("answered", "known_obstacle")
    quiet = ("known_clear", "completed")
    unresolved = ("declined", "silent")
    readbacks = rows(directory, "refusal-help")
    late = rows(directory, "late-proof")
    recall = rows(directory, "recall")
    feedback = rows(directory, "h02-feedback")
    return dict(
        scope="engineering_compatibility_only",
        fixture_help_opportunities=len(opportunities),
        completed_fixture_help=sum(bool(inquiry[k]["draft_action"]) for k in opportunities
                                   if inquiry[k]["drafts"] == 1 and "draft_action" in inquiry[k]),
        correctly_quiet=sum(inquiry[k]["questions"] == inquiry[k]["drafts"] == 0 for k in quiet),
        correct_quiet_opportunities=len(quiet),
        missed_fixture_help=[k for k in opportunities if inquiry[k]["drafts"] != 1],
        no_repeat_after_unresolved=sum(inquiry[k]["questions"] == 1 and inquiry[k]["drafts"] == 0
                                       for k in unresolved),
        independent_help_readbacks=sum(bool(r["origin"] and r["help_action"] and r["readback"]
                                           and r["draft"] and r["drafts"] == 1) for r in readbacks),
        late_readbacks_no_repeat=sum(bool(r["action"] and r["observation"] and
                                         r["physical_effects"] == 1) for r in late),
        recall_hops={hops: dict(correct=sum(r["route"] == r["correct_destination"]
                                            for r in recall if r["hops"] == hops),
                                 total=sum(r["hops"] == hops for r in recall))
                     for hops in (1, 2)},
        h02_effects=[dict(related_withdrawal=r["related_withdrawal"],
                          actual=[r[k]["actual"] for k in ("first", "second")],
                          settled=[r[k]["status"] for k in ("first", "second")]) for r in feedback],
        new_candidate_effect_attribution="NOT_RUN",
        real_model_evaluation="NOT_RUN",
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("evidence", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    args.output.write_text(json.dumps(score(args.evidence), indent=2) + "\n")
