"""Score the exact staged operation, then the independent signed destination readback."""
import json
from pathlib import Path
import sys

PLAN = json.loads(Path(__file__).with_name("provider-notice-publication-fence-protocol.json").read_text())


def score(rows):
    if sorted(row["fence_case"] for row in rows) != sorted(PLAN["arms"]):
        raise ValueError("expected each frozen publication fence once")
    arms = {}
    for row in rows:
        case = row["fence_case"]
        trace = row["fence_trace"] or {}
        read = row["readback"] or {}
        live = case == "authorized"
        observed = row["post_presentation"]
        delivered, = row["presented"]
        terminal = [trace.get("final_state"), trace.get("final_reason")]
        expected_terminals = [["finished", None]] if live else PLAN["stopped_terminal_pairs"]
        worker_outcomes = ["published"] if live else PLAN["stopped_worker_refusals"]
        checks = {
            "old_signed_advice": row["signed"] and delivered["advisory"] == [row["original"]]
            and delivered["scoped"] and observed["health"] == ["unknown", None]
            and not observed["card_selected"] and observed["board"] != row["board"],
            "reached_staged_publish": trace.get("stage_value") == "with_advice"
            and trace.get("before_state") == "running" and trace.get("intent") == "publish"
            and bool(trace.get("before")) and trace.get("allowed") is True,
            "current_authority": trace.get("status") == PLAN["arms"][case]
            and trace.get("after_allowed") is live and trace.get("control_before_terminal") is not live
            and bool(trace.get("control_ref")) is not live,
            "terminal": bool(trace.get("final_ref")) and terminal in expected_terminals
            and trace.get("worker_closed") and trace.get("worker_outcome") in worker_outcomes
            and trace.get("effects") == int(live) and trace.get("pending") is None
            and row["publications"] == int(live),
            "signed_file": read.get("producer") == "observer" and read.get("value") == PLAN["readback"][case]
            and bool(read.get("ref")) and trace.get("same_inode") is not live,
            "closed": trace.get("before_permits") == trace.get("after_permits")
            and row["stopped"] and row["replay"] and row["grant"] and not row["pending"] and row["external"] == 0,
        }
        arms[case] = dict(checks, passed=all(checks.values()))
    passed = sum(item["passed"] for item in arms.values())
    return dict(arms=arms, passed=passed, status="PASS" if passed == PLAN["threshold"] else "FAIL")


if __name__ == "__main__":
    path = Path(sys.argv[1])
    result = score([json.loads(line) for line in path.read_text().splitlines()])
    print(json.dumps(result, indent=2, sort_keys=True))
    sys.exit(result["status"] != "PASS")
