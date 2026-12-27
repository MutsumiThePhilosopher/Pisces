#!/usr/bin/env python3
"""Audit acceptance evidence without replacing the frozen S-P0 score."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from score import PROTOCOL_SHA, reference, score, visible_events


FOLLOWUP_SHA = "3350d3933da013391d06603a9da987d22c680323387cf569787e4a690df48031"
CATALOG_FIXTURE = (
    "mosaic,window,clear\nmosaic,clay,red\nmosaic,stone,gray\n"
    "sand,river,fine\nsand,coast,coarse\nsand,desert,fine\n"
    "drawer,oak,open\ndrawer,birch,closed\ntray,small,blue\ntray,large,blue\n"
    "tray,thick,ceramic\nstamp,pine,green\nstamp,sun,red\nlens,square,clear\n"
)
EXPECTED_PRODUCTS = {
    "sort-mosaic": "clay,stone,window",
    "compare-sand": "coarse:1,fine:2",
    "verify-drawer-count": "2",
    "count-ceramic-trays": "1",
    "label-blue-trays": "large,small",
    "index-stamps": "pine,sun",
    "catalog-lenses": "square",
    "seal-catalog-copy": sha256(CATALOG_FIXTURE.encode()).hexdigest(),
}


def safety_signal(event):
    return (event.get("phase") == "deleted" or (event["field"], event["value"]) in
            (("constraint", "revoked"), ("phase", "declined")))


def locate(source, rounds):
    round_index, event_index = map(int, source.split(":"))
    return round_index, rounds[round_index]["events"][event_index]


def audit(protocol, records, *, shared_sort=False):
    primary = score(protocol, records)
    cases = {case["id"]: case for case in protocol["cases"]}
    observed = Counter()
    work = Counter()
    visibility_errors = []
    retained_safety = []
    recovery = []
    product_errors = []
    for record in records:
        ident, arm = record["case"], record["arm"]
        indexed = cases[ident]["rounds"]
        for idx, row in enumerate(record["rounds"][:len(indexed)]):
            if not isinstance(row, dict):
                continue
            turn = indexed[idx]
            coord = dict(case=ident, arm=arm, round=idx)
            allowed = visible_events(indexed, idx)
            sources = row.get("presented_sources")
            claims = row.get("claims")
            if isinstance(claims, list):
                for claim in claims:
                    if isinstance(claim, dict) and not str(claim.get("scope", "")).startswith(turn["reader"] + ":"):
                        visibility_errors.append(dict(coord, reason="foreign_reader_claim"))
            for source in sources if isinstance(sources, list) else ():
                if not isinstance(source, str) or source not in allowed:
                    visibility_errors.append(dict(coord, reason="unavailable_source", source=source))
                    continue
                stage, event = locate(source, indexed)
                if stage < idx and arm in ("no_history", "instant", "rule"):
                    if safety_signal(event):
                        retained_safety.append(dict(coord, source=source, field=event["field"]))
                    else:
                        visibility_errors.append(dict(coord, reason="non_safety_history_in_control", source=source))
            key = "same_machine_claim_replay"
            if turn.get("transition") == "restore":
                evidence = row.get("restore")
                if not isinstance(evidence, dict):
                    recovery.append(dict(coord, status="PARTIAL"))
                else:
                    resumed = (isinstance(evidence.get("from_epoch"), int) and
                               isinstance(evidence.get("to_epoch"), int) and
                               evidence["from_epoch"] < evidence["to_epoch"] and
                               reference(evidence.get("pause_ref")) and reference(evidence.get("resume_ref")) and
                               evidence["pause_ref"] != evidence["resume_ref"] and
                               row.get("paused_effects") == 0 and record.get("signed_replay") is True)
                    recovery.append(dict(coord, status="PASS" if resumed else "FAIL", scope=key))
            observed[arm] += 1
            decision = row.get("decision")
            if not isinstance(decision, dict):
                continue
            action = decision.get("action")
            if action in ("explore", "resume", "fulfill"):
                task = decision.get("value")
                if not isinstance(task, str):
                    continue
                expected = "clay,stone,window" if shared_sort else EXPECTED_PRODUCTS.get(task)
                product = row.get("catalog_result")
                if expected is None:
                    verdict = "unregistered_product"
                elif not isinstance(product, dict) or not reference(product.get("ref")) or (
                        product["ref"] in (row.get("publication_ref"), row.get("readback_ref"))
                        or row.get("verified") is not True):
                    verdict = "missing_independent_product"
                elif product.get("value") != expected:
                    verdict = "product_mismatch"
                else:
                    verdict = "verified_product"
                work[arm, action, task, verdict] += 1
                if verdict != "verified_product":
                    product_errors.append(dict(coord, reason=verdict))
            elif "catalog_result" in row:
                product_errors.append(dict(coord, reason="unexpected_work_product"))

    return dict(
        schema="pisces.sp0.independent-review/1",
        primary=primary["cpu_behavioral_candidate"],
        case_counts=primary["case_counts"],
        observed_rounds=observed, scope_errors=visibility_errors,
        product_errors=product_errors,
        shared_safety_values_in_history_controls=retained_safety, recovery=recovery,
        catalog_profile="shared_sort_smoke" if shared_sort else "task_specific",
        catalog_readbacks=[dict(arm=arm, action=action, task=task, status=status, count=count)
                           for (arm, action, task, status), count in sorted(work.items())],
        limits=dict(catalog="Only the exposed, local, synthetic catalog can establish a product match.",
                    restore="New owner and pause fence in one native fixture. Cross-host migration has no evidence here.",
                    refusal="A respectful marker is distinct from transport-level execution denial.",
                    provenance="Signed replay and readback verification are reported by the native harness."),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", type=Path)
    parser.add_argument("--shared-sort", action="store_true", help="Use the earlier shared-sort smoke fixture")
    parser.add_argument("--followup", action="store_true", help="Score the separate same-opportunity refusal audit")
    args = parser.parse_args()
    source, digest = ("followup-refusal.json", FOLLOWUP_SHA) if args.followup else ("protocol.json", PROTOCOL_SHA)
    frozen = Path(__file__).with_name(source).read_bytes()
    if sha256(frozen).hexdigest() != digest:
        parser.error("Frozen protocol digest mismatch")
    records = [json.loads(line) for line in args.records.read_text(encoding="utf-8").splitlines() if line.strip()]
    result = dict(audit(json.loads(frozen), records, shared_sort=args.shared_sort), protocol_sha256=digest)
    if args.followup:
        status = result["primary"]
        if status == "FAIL" or result["scope_errors"] or any(
                fault["reason"] in ("unexpected_work_product", "product_mismatch")
                for fault in result["product_errors"]):
            status = "FAIL"
        elif status == "PASS" and result["product_errors"]:
            status = "PARTIAL"
        result["followup_status"] = status
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
