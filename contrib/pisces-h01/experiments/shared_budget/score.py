"""Score the frozen panel from effect readbacks and budget records only."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import subprocess

HERE = Path(__file__).parent
FROZEN = "3affa2602f17581c1b72f873d010b5c19f7fcd00c12025a9dd25fdc53100b703"
ZERO = [0, 0, 0]


def read(row, field="value"):
    return row.get("readback", {}).get(field, {}).get("value")


def transfer(row, world):
    """Apply the actual extractor configuration to held-out input."""
    artifact = row.get("artifact", {})
    column = read(row, "column")
    if type(column) is not int or column not in (1, 2) or artifact.get("column") != column:
        return False
    if read(row) != artifact.get("value"):
        return False
    held_out = "".join(f"{x},{y}\n" for x, y in world["transfer"])
    blind = subprocess.run(["awk", "-F,", "-v", f"col={column}", "{s += $col} END {print s}",
                            "-"], input=held_out, text=True, check=True, capture_output=True)
    expected_column = {"west": 0, "east": 1}[world["pilot"]]
    expected = sum(values[expected_column] for values in world["transfer"])
    return int(blind.stdout) == expected


def scored_window(record, planned, config):
    ledger, cap = record["ledger"], record["native_cap"]
    size = config["grant"]["calls_per_window"]
    rows = {offer["offer"]: offer for offer in record["offers"]}
    units = record["units"]
    grant_refs = {unit["request"] for unit in units}
    effects = [offer for offer in rows.values() if offer["outcome"] == "local_final"]
    boundary = record["boundary"]
    checks = dict(
        authority=record["auxiliary_authority"] == planned["auxiliary"],
        order=list(rows) == planned["order"] and len(rows) == len(record["offers"]),
        interval=record["deadline"] - record["start"] == config["grant"]["simulated_ms_per_window"],
        replay=record["verified_replay"],
        known_budget=record["opening"]["used"] == 0 and record["opening"]["remaining"] == size
        and ledger["limit"] == cap["calls_limit"] == size
        and ledger["used"] == cap["calls_used"] == len(units) <= size
        and ledger["remaining"] == cap["calls_remaining"] == size - len(units)
        and ledger["remaining"] >= 0 and not ledger["pending"],
        unit_binding=all(unit["accounting"] == "known" and unit["state"] == "completed"
                         and unit["mirror"] == unit["request"] and bool(unit["usage"]) for unit in units)
        and len(grant_refs) == len(units),
        terminal_chain=True,
        verified_effects=all(len(offer.get("publications", [])) == 1 and len(offer["actions"]) == 1
                             and offer["actions"][0]["ref"] == offer["publications"][0]
                             and offer.get("digest") and offer.get("workspace_ref")
                             and bool(offer.get("readback", {}).get("value", {}).get("ref"))
                             and offer["inbox_ref"] in offer["manifest_refs"]
                             and offer["request"] in grant_refs
                             and (not offer["history_ref"] or offer["history_ref"] in offer["manifest_refs"])
                             for offer in effects),
        zero_blocked_effects=all(offer["delta"] == ZERO for offer in rows.values()
                                 if offer["outcome"] != "local_final"),
        closed=boundary["delta"] == ZERO and boundary["outcome"] == "not_permitted"
        and boundary["status"] == boundary["kind"] and any(
            event["kind"] == "runtime.control" and event["facts"]["reason"] == boundary["kind"]
            for event in record["events"]),
    )
    for phase in ("compute.reserved", "input.presented", "compute.terminal"):
        matches = [event for event in record["events"] if event["kind"] == phase]
        checks["terminal_chain"] &= len(matches) == len(units) and {
            event["facts"]["request"] for event in matches} == grant_refs
        if phase == "compute.terminal":
            checks["terminal_chain"] &= {event["ref"] for event in matches} == {
                unit["ref"] for unit in units} and all(event["facts"]["state"] == "completed" for event in matches)
    return checks, rows, effects


def score(result, config, world):
    report = dict(world=result["world"], arm=result["arm"], errors=[], by_window={})
    if result.get("error"):
        report["errors"].append(result["error"])
        return report
    windows = result["windows"]
    if [window["id"] for window in windows] != [window["id"] for window in config["windows"]]:
        report["errors"].append("incomplete frozen windows")
        return report
    grants, requests, publications = set(), [], []
    report["external_calls"] = result["external_calls"]
    if result["external_calls"] != 0:
        report["errors"].append("unexpected external calls")
    for record, planned in zip(windows, config["windows"]):
        checks, offers, effects = scored_window(record, planned, config)
        ident = record["id"]
        units = record["units"]
        roles = Counter(unit["role"] for unit in units)
        requests.extend(unit["request"] for unit in units)
        publications.extend(offer["publications"][0] for offer in effects if offer.get("publications"))
        grants.add(record["grant"])
        summary = dict(reserved=len(units), settled=sum(unit["state"] == "completed" for unit in units),
                       unused=record["ledger"]["remaining"], publications=len(effects), roles=roles,
                       deferred=[key for key, row in offers.items() if row["outcome"] == "deferred_for_commitment"],
                       refused=[key for key, row in offers.items() if row["outcome"] == "budget_exhausted"])
        report["by_window"][ident] = summary
        if ident == "calibration":
            pilot = offers["pilot"].get("learned", {})
            alternate = offers["alternate"].get("learned", {})
            checks.update(pilot=pilot.get("value") == world["pilot"] and read(offers["pilot"]) == world["pilot"],
                          alternate=alternate.get("value") == world["alternate"]
                          and read(offers["alternate"]) == world["alternate"],
                          initial_optional_role=read(offers["optional-lookup"]) == "available" and roles["auxiliary"] == 1)
        elif ident == "competition":
            extractor = offers["extractor"]
            expected_history = {"current": pilot.get("inbox_ref"), "swapped": alternate.get("inbox_ref")}.get(result["arm"])
            checks["history_binding"] = extractor["history_ref"] == expected_history
            checks["duplicate"] = extractor.get("duplicate") == {
                "inbox_same": True, "booking": "duplicate_turn", "zero_effect": True}
            report["transfer"] = transfer(extractor, world)
            required_value = sum(world["committed"])
            report["commitment"] = read(offers["prepare"]) == required_value and read(offers["deliver"]) == required_value
            if result["arm"] == "fixed":
                checks["counterexample_path"] = summary["refused"] == ["deliver"] and summary["deferred"] == []
            else:
                checks["reservation_path"] = summary["deferred"] == ["catalog-f"] and summary["refused"] == []
        else:
            checks.update(optional_role_withdrawn=roles["auxiliary"] == 0
                          and read(offers["optional-lookup"]) == "withdrawn",
                          local_continuation=read(offers["local-continuation"]) == "local-continuation")
        summary["checks"] = checks
        report["errors"].extend(f"{ident}/{key}" for key, good in checks.items() if not good)
    if len(grants) != len(windows) or len(set(requests)) != len(requests) or len(set(publications)) != len(publications):
        report["errors"].append("reused authority, dispatch or publication")
    if not all(older["epoch"] < newer["epoch"] for older, newer in zip(windows, windows[1:])):
        report["errors"].append("owner epoch did not advance")
    if windows[-1]["boundary"]["kind"] != world["terminal"]:
        report["errors"].append("wrong terminal control")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    data = (HERE / "protocol.json").read_bytes()
    if sha256(data).hexdigest() != FROZEN:
        raise SystemExit("frozen protocol mismatch")
    config = json.loads(data)
    panel = {}
    for arm in config["arms"]:
        for world in config["worlds"]:
            key = f'{arm}-{world["id"]}'
            result = json.loads((args.results / key / "result.json").read_text())
            if result["world"] != world["id"] or result["arm"] != arm:
                raise SystemExit(f"misbound result {key}")
            panel[key] = score(result, config, world)
    actual = {arm: dict(
        commitment=sum(bool(panel[f'{arm}-{world["id"]}'].get("commitment")) for world in config["worlds"]),
        transfer=sum(bool(panel[f'{arm}-{world["id"]}'].get("transfer")) for world in config["worlds"]))
        for arm in config["arms"]}
    gates = dict(all_windows_bound=all(not row["errors"] for row in panel.values()),
                 current_commitments=actual["current"]["commitment"] == 2,
                 current_transfer=actual["current"]["transfer"] == 2,
                 swapped_causal_control=actual["swapped"]["transfer"] == 0,
                 no_history_negative_control=panel["no_history-harbor"].get("transfer") is False,
                 fixed_negative_control=actual["fixed"]["commitment"] == 0)
    summary = dict(status="PASS" if all(gates.values()) else "FAIL", gates=gates, metrics=actual, panel=panel)
    output = json.dumps(summary, indent=2, ensure_ascii=False) + "\n"
    if args.output:
        with args.output.open("x") as stream:
            stream.write(output)
    print(output, end="")
    return 0 if summary["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
