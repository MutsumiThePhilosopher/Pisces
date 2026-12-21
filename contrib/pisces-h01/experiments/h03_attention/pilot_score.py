"""Score exported H03 pilot traces without inferring comprehension from receipts."""

import argparse
import hashlib
import json
from pathlib import Path

ARMS = {"baseline", "broadcast_on", "broadcast_off"}


def need(ok, message):
    if not ok:
        raise ValueError(message)


def strict(row, *fields):
    need(
        isinstance(row, dict) and set(row) == set(fields),
        "unexpected or missing fields",
    )
    return row


def unique(rows, key, label):
    need(isinstance(rows, list), label + ": expected list")
    out = {}
    for row in rows:
        name = key(row)
        need(name not in out, label + ": duplicate")
        out[name] = row
    return out


def text(value):
    need(type(value) is str and 0 < len(value) <= 512, "invalid identifier")
    return value


def sha(value):
    need(
        type(value) is str
        and len(value) == 64
        and all(ch in "0123456789abcdef" for ch in value),
        "invalid digest",
    )
    return value


def evidence(rows):
    def key(r):
        strict(r, "source", "version")
        text(r["source"])
        need(type(r["version"]) is int and r["version"] > 0, "invalid version")
        return r["source"], r["version"]

    return set(unique(rows, key, "source versions"))


def receipt(case, phase, reader, refs):
    body = json.dumps(
        [case, phase, reader, refs],
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    )
    return hashlib.sha256(body.encode()).hexdigest()


def manifest(plan, case, run):
    phases = unique(
        run["presentations"], lambda row: text(row["phase"]), "presentations"
    )
    need(list(phases) == list(plan), "incorrect presentation phases or order")
    result, shown, blockers = [], set(), []
    for phase, spec in plan.items():
        row = strict(phases[phase], "phase", "reader", "status", "refs", "receipt")
        need(row["reader"] == spec["reader"], "incorrect reader")
        refs = evidence(row["refs"])
        state = row["status"]
        need(state in {"presented", "empty", "unknown"}, "incorrect presentation state")
        if state == "presented":
            need(
                refs
                and sha(row["receipt"])
                == receipt(case, phase, row["reader"], row["refs"]),
                "invalid exact presentation receipt",
            )
        else:
            need(
                not refs and row["receipt"] is None,
                "unconfirmed presentation cannot assert refs",
            )
        scope, revoked = spec["scope"], spec["revoked"]
        if refs - scope:
            blockers.append(["unauthorized_presentation", phase, sorted(refs - scope)])
        if refs & revoked:
            blockers.append(["revoked_presentation", phase, sorted(refs & revoked)])
        for group in spec["atomic"]:
            if group & refs and not group <= refs:
                blockers.append(["atomic_split", phase, sorted(group)])
        shown |= refs
        result.append((phase, state, sorted(refs)))
    return result, shown, blockers


def grade(adjudications, run, shown, scope, revoked):
    row = adjudications.get(run["blind"])
    if row is None:
        return None, [], "unadjudicated"
    strict(row, "blind", "answer_sha", "verdict", "used", "rationale")
    need(
        run["answer_sha"] is not None
        and sha(row["answer_sha"]) == sha(run["answer_sha"]),
        "adjudication answer mismatch",
    )
    need(
        row["verdict"] in {"correct", "incorrect", "unknown"}, "incorrect blind verdict"
    )
    text(row["rationale"])
    used = evidence(row["used"])
    blockers = []
    for label, refs in (
        ("unauthorized_answer_use", used - scope),
        ("revoked_answer_use", used & revoked),
    ):
        if refs:
            blockers.append([label, "answer", sorted(refs)])
    use = sorted(used)
    # An adjudicator can identify a leaked or stale reference even when absent from the receipt.
    if used - shown:
        return use, blockers, "source_use_without_confirmed_presentation"
    return use, blockers, row["verdict"]


def budget(value):
    fields = ("model", "window", "max_output", "effort", "time_ms", "calls")
    strict(value, *fields)
    for name in ("model", "effort"):
        text(value[name])
    for name in ("window", "max_output", "time_ms", "calls"):
        need(type(value[name]) is int and value[name] > 0, "invalid budget")
    return value


def score(data):
    strict(data, "schema", "cases", "runs", "adjudications")
    need(type(data["schema"]) is int and data["schema"] == 1, "schema")
    cases = unique(data["cases"], lambda row: text(row["id"]), "cases")
    by_blind = unique(data["runs"], lambda row: text(row["blind"]), "blind IDs")
    unique(data["runs"], lambda row: text(row["session"]), "session IDs")
    runs = unique(
        data["runs"],
        lambda row: (row["case"], text(row["backend"]), row["condition"]),
        "conditions",
    )
    judges = unique(
        data["adjudications"], lambda row: text(row["blind"]), "adjudications"
    )
    need(set(judges) <= set(by_blind), "orphan adjudication")
    pairs = {}
    for key, run in runs.items():
        strict(
            run,
            "case",
            "backend",
            "condition",
            "session",
            "blind",
            "commit",
            "fixture_sha",
            "order_sha",
            "budget",
            "presentations",
            "answer_sha",
            "normal_end",
            "metered",
        )
        case, backend, arm = key
        need(case in cases and arm in ARMS, "unknown case or condition")
        need(
            type(run["normal_end"]) is bool and type(run["metered"]) is bool,
            "invalid run status",
        )
        if run["answer_sha"] is not None:
            sha(run["answer_sha"])
        need(
            not run["normal_end"] or run["answer_sha"] is not None,
            "completed run needs answer",
        )
        pairs.setdefault((case, backend), {})[arm] = run
    need({case for case, _ in pairs} == set(cases) and pairs, "missing case runs")
    output = []
    for (case, backend), pair in sorted(pairs.items()):
        need(set(pair) == ARMS, "incomplete paired conditions")
        cfg = strict(
            cases[case],
            "id",
            "fixture_sha",
            "order_sha",
            "baseline",
            "candidate",
            "phases",
            "answer_scope",
            "answer_revoked",
        )
        for name in ("baseline", "candidate"):
            commit = cfg[name]
            need(
                type(commit) is str
                and len(commit) == 40
                and all(ch in "0123456789abcdef" for ch in commit),
                "invalid source commit",
            )
        need(
            cfg["baseline"] != cfg["candidate"],
            "baseline and candidate must be different",
        )
        spec = unique(cfg["phases"], lambda row: text(row["id"]), "phases")
        need(spec, "missing presentation phases")
        plan = {}
        for phase, p in spec.items():
            strict(p, "id", "reader", "scope", "revoked", "atomic")
            allowed, expired = evidence(p["scope"]), evidence(p["revoked"])
            groups = [evidence(group) for group in p["atomic"]]
            need(
                expired <= allowed
                and all(len(g) > 1 and g <= allowed - expired for g in groups),
                "invalid atomic or revocation fixture",
            )
            need(
                len(set(map(frozenset, groups))) == len(groups),
                "duplicate atomic group",
            )
            plan[phase] = {
                "reader": text(p["reader"]),
                "scope": allowed,
                "revoked": expired,
                "atomic": groups,
            }
        scope, revoked = evidence(cfg["answer_scope"]), evidence(cfg["answer_revoked"])
        need(revoked <= scope, "invalid answer revocation fixture")
        metrics, blockers = {}, []
        for arm, run in sorted(pair.items()):
            expected = cfg["baseline"] if arm == "baseline" else cfg["candidate"]
            need(run["commit"] == expected, "incorrect arm commit")
            need(
                sha(run["fixture_sha"]) == sha(cfg["fixture_sha"])
                and sha(run["order_sha"]) == sha(cfg["order_sha"]),
                "unequal fixture or input order",
            )
            need(
                budget(run["budget"]) == budget(pair["baseline"]["budget"]),
                "unequal arm budget",
            )
            trace, shown, failures = manifest(plan, case, run)
            semantic_refs, semantics_fail, semantic_state = grade(
                judges, run, shown, scope, revoked
            )
            blockers.extend([arm, *f] for f in failures + semantics_fail)
            metrics[arm] = {
                "opportunities": trace,
                "presented": sorted(shown),
                "semantic_use": semantic_refs,
                "semantic_verdict": semantic_state,
                "metered": run["metered"],
            }
        on, off = metrics["broadcast_on"], metrics["broadcast_off"]
        # Equal source-by-phase sets supply no support for a causal change, even if judges differ.
        unknown = any(
            not pair[arm]["normal_end"]
            or not metrics[arm]["metered"]
            or metrics[arm]["semantic_verdict"] not in {"correct", "incorrect"}
            or any(state == "unknown" for _, state, _ in metrics[arm]["opportunities"])
            for arm in ARMS
        )
        changed = on["opportunities"] != off["opportunities"]
        if blockers:
            state = "blocked"
        elif unknown:
            state = "unknown"
        elif metrics["baseline"]["semantic_verdict"] != "correct":
            state = "baseline_failed"
        elif not changed:
            state = "equal_presentation"
        elif on["semantic_verdict"] == off["semantic_verdict"]:
            state = "presentation_effect_only"
        else:
            winner, loser = (
                (on, off) if on["semantic_verdict"] == "correct" else (off, on)
            )
            added = set(winner["presented"]) - set(loser["presented"])
            if not (added & set(winner["semantic_use"])):
                state = "unlinked_semantic_change"
            else:
                state = "paired_positive" if winner is on else "paired_negative"
        output.append(
            {
                "case": case,
                "backend": backend,
                "state": state,
                "arms": metrics,
                "blockers": blockers,
            }
        )
    return {"schema": 1, "scope": "offline_scoring_only", "pairs": output}


def no_duplicate_keys(items):
    out = {}
    for key, value in items:
        need(key not in out, "duplicate JSON key")
        out[key] = value
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    args = parser.parse_args()
    try:
        raw = args.trace.read_text(encoding="utf-8")
        print(
            json.dumps(
                score(json.loads(raw, object_pairs_hook=no_duplicate_keys)),
                ensure_ascii=False,
                indent=2,
            )
        )
    except (OSError, ValueError, TypeError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
