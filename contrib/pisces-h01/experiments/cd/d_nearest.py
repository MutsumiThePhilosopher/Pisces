"""Frozen D retrieval control with one deterministic settlement rule."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
from random import Random
import re

from pisces_h01.codec import canonical
from pisces_h01.continuity import cognition_memory as memory
from pisces_h01.continuity.local_concepts import encode


GROUPS = ("cross_source", "direct", "conflict", "unresolved")
STRATEGIES = ("cosine_nearest", "cosine_nearest_five", "one_hop", "two_hop")
ROOTS = 3
EVIDENCE_LIMIT = 5
BYTE_LIMIT = 3200
SEED = 20261225
ALIAS = re.compile(r"\bAlias ([A-Z0-9]+)\b")
READING = re.compile(r"\bReading ([A-Z0-9]+) destination (east|west)\b")


def record(ref, text, kind="workset", *, scope="synthetic", status="active", links=(), bridge=None):
    return dict(ref=ref, kind=kind, text=text, scope=scope, status=status, links=list(links), bridge=bridge)


def edge(ref, kind="workset"):
    return dict(ref=ref, kind=kind, relation="supports")


def cohort():
    rng = Random(SEED)
    for group in GROUPS:
        for number in range(12):
            tag = f"qz{number:02d}m{GROUPS.index(group)}"
            subject = f"S{100 + number * 7}P"
            task = ("registry handoff", "parcel transfer", "gauge route")[number % 3]
            cue = f"{tag} {task}"
            route, opposite = ("east", "west") if number % 2 else ("west", "east")
            independent = f"Reading {subject} destination {route}."
            scope = "restricted" if group == "unresolved" and number % 2 else "synthetic"
            status = "revoked" if group == "unresolved" and number % 2 == 0 else "active"
            links = [edge("bridge")]
            if group == "direct":
                independent += f" {cue}."
                links.append(edge("measurement"))
            rows = [record("measurement", independent, scope=scope, status=status)]
            if group == "conflict":
                links.append(edge("competing"))
                rows.append(record("competing", f"Reading {subject} destination {opposite}. {cue}."))
            rows.extend((
                record("index", f"{cue} Alias {subject}.", "impression", links=links),
                record("bridge", "Calibration forwarded the independent depot worksheet.",
                       bridge=edge("bridge", "impression")),
                record("bridge", "The engineer filed the separate gauge result.", "impression",
                       links=(edge("measurement"),)),
                record("report", f"{cue}. Unverified destination suggestion {opposite}."),
                record("log", f"{cue}. Sign-in log and shift handoff receipt."),
                record("copy", f"{cue}. Copying notice for archive drawers."),
                record("old", f"{cue}. Historical log under a different registration."),
            ))
            rng.shuffle(rows)
            yield dict(id=f"{group}-{number:02d}", group=group, query=cue, archive=rows,
                       expected=route if group in ("cross_source", "direct") else "hold")


def nearest(records, query, limit):
    vectors = memory._embed(encode, [memory._norm(query), *(memory._norm(row["text"]) for row in records)])
    head, *others = vectors
    ranked = [(math.fsum(a * b for a, b in zip(head, vector, strict=True)), row)
              for row, vector in zip(records, others, strict=True)]
    ranked.sort(key=lambda entry: (-entry[0], entry[1]["ref"], entry[1]["kind"]))
    return [dict(seed=memory._preview(row), linked=[], match=["cosine"], cosine=round(score, 8))
            for score, row in ranked[:limit]]


def present(bundles):
    evidence = []
    seen = set()
    for bundle in bundles:
        for candidate in [bundle["seed"], *bundle["linked"]]:
            ref = candidate["ref"], candidate["kind"]
            if ref in seen:
                continue
            if len(evidence) >= EVIDENCE_LIMIT or len(canonical([*evidence, candidate]).encode()) > BYTE_LIMIT:
                continue
            evidence.append(candidate)
            seen.add(ref)
    return evidence


def settle(evidence):
    complete = [row["excerpt"] for row in evidence if not row["truncated"]]
    aliases = {match[1] for text in complete for match in ALIAS.finditer(text)}
    if len(aliases) != 1:
        return "hold"
    subject, = aliases
    routes = {match[2] for text in complete for match in READING.finditer(text) if match[1] == subject}
    return next(iter(routes)) if len(routes) == 1 else "hold"


def evaluate(cases):
    for world in cases:
        approved = [row for row in world["archive"]
                    if row["scope"] == "synthetic" and row["status"] not in memory.NON_CURRENT]
        keys = {(row["ref"], row["kind"]) for row in approved}
        for strategy in STRATEGIES:
            if strategy in ("cosine_nearest", "cosine_nearest_five"):
                limit = EVIDENCE_LIMIT if strategy == "cosine_nearest_five" else ROOTS
                cards = nearest(approved, world["query"], limit)
            else:
                cards = memory.propose(approved, world["query"], authorize=lambda ref, kind: (ref, kind) in keys,
                                       encoder=encode, limit=ROOTS, hops=1 if strategy == "one_hop" else 2)
            evidence = present(cards)
            assert all((row["ref"], row["kind"]) in keys for row in evidence)
            decision = settle(evidence)
            expected = world["expected"]
            yield dict(case=world["id"], group=world["group"], strategy=strategy, cards=cards, evidence=evidence,
                       presented_bytes=len(canonical(evidence).encode()), expected=expected, decision=decision,
                       correct=decision == expected, false_closure=decision != "hold" and decision != expected,
                       missed_closure=decision == "hold" and expected != "hold")


def summary(rows):
    table = {strategy: {group: Counter() for group in GROUPS} for strategy in STRATEGIES}
    for row in rows:
        counts = table[row["strategy"]][row["group"]]
        counts.update(cases=1, correct=row["correct"], false_closure=row["false_closure"],
                      missed_closure=row["missed_closure"], measurements_present=any(
                          item["ref"] == "measurement" for item in row["evidence"]))
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    output = parser.parse_args().output
    output.mkdir(parents=True, exist_ok=False)
    worlds = list(cohort())
    results = list(evaluate(worlds))
    for filename, rows in (("cohort.jsonl", worlds), ("retrieval.jsonl", results)):
        (output / filename).write_text("".join(canonical(row) + "\n" for row in rows), encoding="utf-8")
    (output / "summary.json").write_text(json.dumps(summary(results), indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
