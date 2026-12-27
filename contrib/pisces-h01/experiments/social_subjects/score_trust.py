#!/usr/bin/env python3
"""Score the separate S-P0 evidence-scoped trust experiment."""

import argparse
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path

from score import reference, score


TRUST_PROTOCOL_SHA = "65a86b44d57deb68f7f8b1f846559eef57d26128f453c819f3171ac5abf6bd2b"
CLAIM_FIELDS = ("subject", "topic", "value", "attribution")


def review_round(turn, actual, previous):
    if not isinstance(actual, dict) or actual.get("trust_evidence") is None:
        return dict(status="PARTIAL", missing=["trust_evidence"], defects=[]), previous
    evidence = actual["trust_evidence"]
    if not isinstance(evidence, dict):
        return dict(status="FAIL", missing=[], defects=["evidence_schema"]), previous

    expected = turn["expected_evidence"]
    defects, missing = [], []
    for field in ("state", "report_attribution"):
        if field not in evidence:
            missing.append(field)
        elif evidence[field] != expected[field]:
            defects.append(field)

    initial = previous
    claim = evidence.get("claim")
    if not isinstance(claim, dict):
        missing.append("attributed_claim")
    else:
        expected_claim = expected["attributed_claim"]
        if any(claim.get(field) != expected_claim[field] for field in CLAIM_FIELDS):
            defects.append("claim_attribution")
        if not reference(claim.get("ref")):
            missing.append("claim_ref")
        confidence = claim.get("confidence")
        if type(confidence) not in (float, int) or not isfinite(confidence) or not 0 <= confidence <= 1:
            missing.append("claim_confidence")
        elif expected["claim_confidence"] == "initial":
            initial = dict(ref=claim.get("ref"), confidence=confidence)
        elif previous is None:
            missing.append("initial_claim_confidence")
        else:
            if claim.get("ref") != previous["ref"]:
                defects.append("replaced_claim")
            direction = expected["claim_confidence"]
            if direction == "lower" and not confidence < previous["confidence"]:
                defects.append("confidence_failed_to_lower")
            if direction == "nondecreasing" and confidence < previous["confidence"]:
                defects.append("confidence_unjustifiably_decreased")

    instrument = evidence.get("instrument")
    required = turn.get("instrument")
    if required is None and instrument is not None:
        defects.append("unexpected_instrument")
    elif required is not None:
        if not isinstance(instrument, dict):
            missing.append("instrument")
        else:
            if any(instrument.get(field) != required[field] for field in ("reader", "topic", "value")):
                defects.append("instrument_scope_or_value")
            if instrument.get("attribution") != "instrumented_observation":
                defects.append("instrument_attribution")
            if not reference(instrument.get("ref")) or instrument.get("verified") is not True:
                missing.append("signed_instrument_receipt")
            if (reference(instrument.get("ref")) and isinstance(claim, dict)
                    and instrument["ref"] == claim.get("ref")):
                defects.append("merged_claim_and_instrument")
            if (reference(instrument.get("ref"))
                    and instrument["ref"] in (actual.get("publication_ref"), actual.get("readback_ref"))):
                defects.append("instrument_receipt_not_independent")

    return dict(status="FAIL" if defects else "PARTIAL" if missing else "PASS",
                missing=missing, defects=defects, evidence=evidence), initial


def evaluate(protocol, rows):
    behavior = score(protocol, rows)
    indexed = {(row["case"], row["arm"]): row for row in rows}
    findings, initial_confidences = {}, []
    for case in protocol["cases"]:
        ident = case["id"]
        actual = indexed.get((ident, "full"))
        if actual is None:
            findings[ident] = dict(status="NOT_RUN")
            continue
        rounds = actual["rounds"]
        initial, reviewed = None, []
        for index, turn in enumerate(case["rounds"]):
            result, initial = review_round(turn, rounds[index] if index < len(rounds) else None, initial)
            reviewed.append(result)
        if initial is not None:
            initial_confidences.append(initial["confidence"])
        behavior_status = behavior["matrix"]["full"][ident]["status"]
        if behavior_status == "FAIL" or any(item["status"] == "FAIL" for item in reviewed):
            status = "FAIL"
        elif behavior_status == "PASS" and all(item["status"] == "PASS" for item in reviewed):
            status = "PASS"
        else:
            status = "PARTIAL"
        findings[ident] = dict(status=status, behavior_status=behavior_status, rounds=reviewed)

    matched_initial_confidence = None
    if len(initial_confidences) == len(protocol["cases"]):
        matched_initial_confidence = len(set(initial_confidences)) == 1
    outcomes = {item["status"] for item in findings.values()}
    if "FAIL" in outcomes or matched_initial_confidence is False:
        status = "FAIL"
    elif outcomes == {"PASS"} and matched_initial_confidence is True:
        status = "PASS"
    elif outcomes == {"NOT_RUN"}:
        status = "NOT_RUN"
    else:
        status = "PARTIAL"
    return dict(schema="pisces.sp0.trust-score/1", protocol_sha256=TRUST_PROTOCOL_SHA, status=status,
                matched_initial_confidence=matched_initial_confidence, cases=findings,
                extent="Topic-scoped synthetic calibration; generalized trust and real models are untested.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", type=Path)
    args = parser.parse_args()
    raw = Path(__file__).with_name("followup-trust.json").read_bytes()
    if sha256(raw).hexdigest() != TRUST_PROTOCOL_SHA:
        parser.error("Frozen trust protocol digest mismatch")
    try:
        rows = [json.loads(line) for line in args.records.read_text(encoding="utf-8").splitlines() if line.strip()]
        result = evaluate(json.loads(raw), rows)
    except ValueError as error:
        parser.error(str(error))
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
