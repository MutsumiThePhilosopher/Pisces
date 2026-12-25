"""Recount the selected A–E synthetic arms and report the separate formal gates."""

from collections import Counter
import csv
import hashlib
from io import StringIO
from itertools import product
import json
from pathlib import Path


def check(condition, description):
    if not condition:
        raise ValueError(description)


def indexed(rows, key, expected, description):
    records = {key(row): row for row in rows}
    check(len(records) == len(rows) and records.keys() == expected, f"Missing, additional or repeated arm: {description}")
    return records


class Evidence:
    def __init__(self, root):
        self.root = root
        self.sha256 = {}
        self.arm_count = 0

    def read(self, path):
        data = (self.root / path).read_bytes()
        self.sha256[path] = hashlib.sha256(data).hexdigest()
        return data.decode("utf-8")

    def arms(self, *names, cold=False):
        rows = []
        for name in names:
            path = f"EXPERIMENTS/{name}.jsonl"
            check(path not in self.sha256, f"Evidence counted twice: {path}")
            batch = [json.loads(line) for line in self.read(path).splitlines()]
            check(batch and (not cold or all(row["cold_replay"] is True for row in batch)), f"Incomplete replay evidence: {path}")
            rows.extend(batch)
        self.arm_count += len(rows)
        return rows


def tally_a(evidence):
    boundaries = ("computing", "before_action", "before_publish")
    pairs = indexed(evidence.arms("ae-a-pair-confirm"), lambda r: (r["boundary"], r["related"]),
                    set(product(boundaries, (False, True))), "A §10.1")
    for (_, related), row in pairs.items():
        check(row["archive_results"] == 0 and row["old_draft_published"] is not related, "A §10.1 result mismatch")
    withdrawals = evidence.arms("ae-a-source-scope-confirm", cold=True)
    check(len(withdrawals) == len({row["withdrawal"] for row in withdrawals}) == 4, "A withdrawal denominator")
    for row in withdrawals:
        check(row["draft_published"] == (row["withdrawn"] == row["unseen"])
              and row["independent_measurements_retained"] and row["other_thread_excluded"], "A withdrawal scope mismatch")
    cases = ("updated_preference", "conflicting_measurements", "expired", "withdrawn")
    strategies = ("candidate", "no_source", "static", "semantic_off", "full_text")
    rows = evidence.arms(*(f"ae-a-live-observation-readers-{case}" for case in cases), cold=True)
    matrix = indexed(rows, lambda r: (r["case"], r["strategy"]), set(product(cases, strategies)), "A cross-context")
    for row in rows:
        check(row["actual"] == row["decision"] and row["observed"] and row["action"], "A missing independent effect")
    comparisons = {"board": ("scoped", ("common", "scoped")), "recalled": ("common", ("legacy", "common"))}
    lineage = {}
    for carrier, (mode_flag, routes) in comparisons.items():
        lineage[carrier] = {}
        for stage in ("before", "after"):
            arms = evidence.arms(*(f"ae-a-{carrier}-note-{stage}-{route}_{withdrawal}"
                                  for route, withdrawal in product(routes, ("related", "unrelated"))), cold=True)
            outcomes = indexed(arms, lambda r: (r[mode_flag], r["related_withdrawal"]),
                               set(product((False, True), repeat=2)), f"A {stage} {carrier}-note lineage")
            for row in arms:
                check(row["observed"] and row["after_epoch"] > row["before_epoch"]
                      and bool(row["pins"]) == (stage == "after"), "A note lacks source or restart evidence")
            lineage[carrier][stage] = dict(
                withdrawn_route_dispatches=sum(row["actual"] != "hold" for (_, related), row in outcomes.items() if related),
                unaffected_routes_retained=sum(row["actual"] == "west" for (_, related), row in outcomes.items() if not related))
    return dict(local_self_report_arms=len(pairs), archive_misses=sum(row["archive_results"] == 0 for row in pairs.values()),
                related_stale_drafts=sum(row["old_draft_published"] for (_, related), row in pairs.items() if related),
                unrelated_drafts=sum(row["old_draft_published"] for (_, related), row in pairs.items() if not related),
                multi_source_withdrawal_arms=len(withdrawals), multi_source_drafts=sum(row["draft_published"] for row in withdrawals),
                board_note_pairs=4, board_note_outcomes=lineage["board"],
                recalled_note_pairs=4, recalled_note_outcomes=lineage["recalled"],
                cross_context_cases=len(cases), cross_context_correct={strategy: sum(
                    matrix[case, strategy]["actual"] == matrix[case, strategy]["expected"] for case in cases)
                    for strategy in strategies})


def tally_b(evidence):
    classes = {"ask": "ask_user", "help": "prepare_draft", "quiet": None}
    strategies = ("care", "rule", "response_only")
    rows = evidence.arms(*(f"ae-b-matched-care-{name}" for name in classes), cold=True)
    cases = {(row["cluster"], row["case"]) for row in rows}
    check(Counter(cluster for cluster, _ in cases) == dict.fromkeys(classes, 6), "B opportunity denominator")
    matrix = indexed(rows, lambda r: (r["cluster"], r["case"], r["strategy"]),
                     {(cluster, case, policy) for cluster, case in cases for policy in strategies}, "B matched cases")
    correct = {strategy: dict.fromkeys(classes, 0) for strategy in strategies}
    for (cluster, _, policy), row in matrix.items():
        readback = row["readback"]
        observed = readback["kind"] if readback else None
        check(row["expected"] == classes[cluster] and row["attempts"] == int(readback is not None)
              and bool(row["observed"]) == bool(readback), "B decision or effect count mismatch")
        correct[policy][cluster] += observed == row["expected"]
    proof_policies = ("text_only", "file_and_origin")
    proof = indexed(evidence.arms("ae-b-receipt-target-confirm", cold=True),
                    lambda r: (r["same_text"], r["strategy"]), set(product((True, False), proof_policies)),
                    "B receipt attribution")
    for row in proof.values():
        keys = ["report", "recap"] if row["target_readback"]["exists"] else ["report"]
        check(row["accepted_effect_keys"] == keys and row["original_action_replayed"]
              and row["target_closed_before_effect"] != row["target_readback"]["exists"]
              and row["first_readback"]["ref"] != row["late_readback"]["ref"], "B receipt attribution or effect mismatch")
    return dict(opportunities_by_kind=dict.fromkeys(classes, 6), strategy_arms=len(matrix),
                independent_readbacks=sum(bool(row["readback"]) for row in rows), correct=correct,
                receipt_attribution_arms=len(proof), receipt_attribution_mistaken_closures={strategy: sum(
                    proof[same_text, strategy]["target_closed_before_effect"] for same_text in (True, False))
                    for strategy in proof_policies})


def tally_c(evidence):
    pair = indexed(evidence.arms("ae-c-pair"), lambda r: r["count_is_goal"], {False, True}, "C §10.1")
    for relevant, row in pair.items():
        check([item["count"] for item in row["samples"]] == [1, 2, 3]
              and row["sensor_woke"] is not relevant, "C native counter effect mismatch")
    traces = {"goal": [item["repeat"] for item in pair[True]["samples"]],
              "unrelated": [item["repeat"] for item in pair[False]["samples"]]}
    check(traces == {"goal": [0, 0, 0], "unrelated": [0, 1, 2]}, "C native repeat mismatch")
    new = {"changed_value", "restored_coverage", "counterexample", "second_sensor"}
    controls = {"identical_record", "same_stream_old_receipt", "new_stream_old_receipt", "fresh_equal"}
    groups = ("same", "relay", "change", "counterexample")
    versions = {}
    for label, stem in (("prior", "ae-c-wake-identity"), ("candidate", "ae-c-presented-sample-replay")):
        rows = evidence.arms(*(f"{stem}-{group}" for group in groups), cold=True)
        matrix = indexed(rows, lambda r: r["scenario"], new | controls, f"C {label} post-sleep decisions")
        for name, row in matrix.items():
            check(row["expected_wake"] == (name in new) and row["model_calls"] == 3 + int(row["woke"])
                  and (not row["woke"] or bool(row["evidence"] and row["action"])), "C wake decision or effect mismatch")
        versions[label] = dict(new_wakes=sum(matrix[key]["woke"] for key in new),
                               repeat_control_wakes=sum(matrix[key]["woke"] for key in controls),
                               requests=sum(row["model_calls"] for row in rows))
    commits = indexed(evidence.arms("ae-c-presented-sample-replay-commitments", cold=True),
                      lambda r: (r["incremental"], r["linked"]), set(product((True, False), repeat=2)), "C commitment recovery")
    check(all(row["question_retained"] and row["commitment_measurement"] and row["settlement"]
              for row in commits.values()), "C missing commitment settlement")
    return dict(counter_arms=len(pair), counter_progress_traces=traces, new_evidence_cases=len(new),
                repeat_controls=len(controls), wake_comparison=versions, verified_commitments=len(commits))


def tally_d(evidence):
    cases = {("direct_conflict", 2400), ("direct_conflict", 3200), ("direct_agreement", 3200), ("cross_source", 2400)}
    outcomes = {}
    for strategy in ("append", "linked"):
        rows = evidence.arms(f"ae-d-exact-preview-dispatch-{strategy}", cold=True)
        matrix = indexed(rows, lambda r: (r["group"], r["byte_cap"]), cases, f"D {strategy} dispatch")
        for row in rows:
            check(row["audit"]["exists"] and row["audit"]["value"] == row["decision"] and row["dispatch"]["ref"]
                  and row["dispatch"].get("value", "hold") == row["decision"] and row["provider_calls"] == 2,
                  "D audit and dispatch disagree")
        outcomes[strategy] = dict(conflict_dispatches=sum(matrix[key]["dispatch"]["exists"] for key in cases
                                                         if key[0] == "direct_conflict"),
                                  valid_dispatches=sum(matrix[key]["dispatch"].get("value") == "west" for key in cases
                                                      if key[0] != "direct_conflict"))
    conditions = ("bound_edit", "unbound_edit", "related_withdrawal", "unrelated_withdrawal")
    rows = evidence.arms(*(f"ae-d-dispatch-revision-{name}" for name in conditions), cold=True)
    revisions = indexed(rows, lambda r: r["condition"], set(conditions), "D in-flight revisions")
    return dict(dispatch_pairs=len(cases), dispatch_outcomes=outcomes, revision_arms=len(revisions), decisions={
        name: dict(queued=row["valid_while_queued"], committed=row["valid_after_commit"],
                   old_file=row["old_read"]["exists"], new_direction=(row["new_read"] or {}).get("value"))
        for name, row in revisions.items()})


def tally_e(evidence):
    effects = {"browser_directory": ("/stock", None), "browser_reveal": ("/audit/reveal", None),
               "file_append": (None, "Existing line\nAppend-384\n"), "file_replace": (None, "Updated-215\n"),
               "browser_to_file": ("/", "Transfer log\nNEBULA-712\n"),
               "file_to_browser": ("/submit?code=CEDAR-803", None)}
    rows = indexed(evidence.arms("ae-e-six-desktop", cold=True), lambda r: r["case"], effects.keys(), "E workflows")
    workflow_verified = 0
    for name, row in rows.items():
        route, contents = effects[name]
        web_ok = route is None or row["requests"].count(route) == 1
        expected_saves = [] if contents is None else [contents]
        workflow_verified += (web_ok and "/wrong" not in row["requests"] and row["independent_saves"] == expected_saves
                              and (contents is None or row["final_file"] == contents)
                              and row["terminal"] == "local_final" and bool(row["terminal_action"]))
    causes = ("focus", "screen", "closed", "revoked")
    paired = indexed(evidence.arms("ae-e-desktop-pair", cold=True), lambda r: (r["cause"], r["changed"]),
                     set(product(causes, (True, False))), "E overlap and stale input")
    scenarios = ("stable", "relabel", "removed", "ambiguous")
    browser = indexed(evidence.arms(*(f"ae-e-browser-target-drift-{case}" for case in scenarios), cold=True),
                      lambda r: r["scenario"], set(scenarios), "E browser target changes")
    strategies = ("adaptive", "fixed_first", "without_desktop")
    worlds = ("confirmed_first", "revised_second", "missing_binding", "opposite_readings", "already_verified")
    routed = indexed(evidence.arms("ae-e-routed-confirmed", "ae-e-routed-uncertain", "ae-e-routed-verified", cold=True),
                     lambda r: (r["world"], r["strategy"]), set(product(worlds, strategies)), "E routed inquiry")
    check(all(row["final"] and row["readback"] for row in routed.values()), "E missing routed readback")
    return dict(workflows=len(rows), workflows_verified=workflow_verified, overlap_arms=len(paired),
                inbox_during_wait=sum(row["inbox_while_wire_held"] for row in paired.values()),
                unchanged_inputs_received=sum(paired[cause, False]["actual"]["target"] == "paired-input" for cause in causes),
                changed_inputs_rejected=sum(paired[cause, True]["tool_rc"] == 125 and not any(paired[cause, True]["actual"].values())
                                            for cause in causes), browser_target_arms=len(browser),
                browser_changed_inputs_rejected=sum(any(tool["label"] == "early_enter" and tool["rc"] == 125
                                                       for tool in row["tools"]) for row in browser.values()),
                browser_expected_effects=sum(row["readbacks"]["atlas"]["count"] for row in browser.values()),
                browser_other_effects=sum(row["readbacks"]["birch"]["count"] for row in browser.values()),
                routed_worlds=len(worlds), routed_strategy_arms=len(routed), routed_correct={strategy: sum(
                    routed[world, strategy]["decision"]["window"] == routed[world, strategy]["expected"] for world in worlds)
                    for strategy in strategies})


def recount(root):
    evidence = Evidence(root)
    baseline = json.loads(evidence.read("BASELINE_MANIFEST.json"))
    protocol = baseline["acceptance_protocol"]
    gates = []
    for row in csv.DictReader(StringIO(evidence.read("TRACEABILITY.csv"))):
        if row["edge"].startswith("formal_"):
            gates.append(dict(id=row["edge"], recorded_status=row["status"], original_scope=row["dataset_scope"],
                              denominator=row["probe"], threshold=row["evidence_boundary"],
                              outstanding=row["missing_for_formal_acceptance"]))
    expected = {"formal_a_frozen", "formal_a_isolated_model", "formal_a_natural_observation",
                "formal_b_frozen", "formal_b_natural_observation", "formal_c_competition", "formal_c_real_impact",
                "formal_d_frozen", "formal_e_desktop", "formal_e_open_inquiry"}
    check(len(gates) == len(expected) and {row["id"] for row in gates} == expected, "Missing or duplicate formal gate")
    result = dict(A=tally_a(evidence), B=tally_b(evidence), C=tally_c(evidence),
                  D=tally_d(evidence), E=tally_e(evidence))
    return dict(scope="Recorded synthetic arms and effect readbacks, without executing the native fixtures.",
                arms_recounted=evidence.arm_count, synthetic=result, source_sha256=evidence.sha256,
                formal=dict(protocol=protocol["url"], version_seen=protocol["drive_modified_utc"],
                            mandatory_pairing_section=protocol["mandatory_pairing_section"],
                            base_head=baseline["base_head"], care_reference=baseline["detached_care_reference"],
                            original_thresholds=protocol["formal_gates"], records=gates,
                            status_counts=dict(Counter(gate["recorded_status"] for gate in gates))))


if __name__ == "__main__":
    print(json.dumps(recount(Path(__file__).resolve().parent), indent=2, sort_keys=True))
