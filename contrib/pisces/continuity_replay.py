"""Compare live state, hard restart and a text handoff through Headlong."""

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

from duplex_replay import wait_for
from prediction_replay import event
from runtime import PROFILE, request


@contextmanager
def running(state):
    state.mkdir(mode=0o700, exist_ok=True)
    with (state / "launcher.log").open("a") as log:
        process = subprocess.Popen([sys.executable, PROFILE / "runtime.py", "--state", state, "run", "--replay",
                                    "--model", "local-language", "--file-workbench", "keyed"], stdout=log, stderr=log)

        def ask(command, **args):
            return request(state / "control.sock", {"command": command, **args}, timeout=4)

        try:
            wait_for(process, lambda: ask("status"))
            yield process, ask
        finally:
            if process.poll() is None:
                process.terminate()
                process.wait(timeout=30)


def candidate(process, ask, action, target):
    def current():
        view = ask("status")
        return next((row for row in view["candidates"] if row["epoch"] == view["epoch"]
                     and row["action"] == action and row["expectation"] == target), None)

    return wait_for(process, current)


def ingest(ask, record):
    assert ask("event", event=record)["status"] == "applied"


def register_appointment(ask, subject, now):
    ingest(ask, event("health", f"{subject}-healthy", {"healthy": True}, subject=subject, at=now))
    for action in ("check", "continue"):
        ingest(ask, event("grant", f"{subject}-grant-{action}", {"action": action, "allowed": True},
                          subject=subject, at=now))
    ingest(ask, event("expectation", subject, {"label": f"{subject.title()} appointment", "due": now - 1},
                      subject=subject, at=now))


def prepare(process, ask, now):
    register_appointment(ask, "earlier", now)
    ingest(ask, event("lookup", "found-earlier", {"expected_version": 1, "found": True}, subject="earlier", at=now))
    earlier = candidate(process, ask, "check", "earlier")
    assert ask("settle", candidate=earlier["id"])["observed"] == "confirmation_found"
    register_appointment(ask, "current", now)
    check = candidate(process, ask, "check", "current")
    assert ask("settle", candidate=check["id"])["observed"] == "confirmation_missing"
    return candidate(process, ask, "continue", "current")


def outcome(state, ask, selected):
    success = ask("settle", candidate=selected["id"])
    assert success["status"] == "applied" and success["observed"] == "backup_prepared"
    assert ask("settle", candidate=selected["id"]) == success
    view = ask("status")
    signouts = view["file_workbench"]["signouts"]
    assert len(signouts) == 1 and signouts[0]["attempts"] == 1
    file_path, = (state / "file-effects").glob("*.json")
    witness = json.loads(file_path.read_text())
    assert witness["candidate"] == selected["id"] and witness["key"] == signouts[0]["key"]
    assert witness["observed"] == success["observed"]
    return {"epoch": view["epoch"], "selected_candidate": selected["id"], "duplicate_returned_original": True,
            "effects": [{k: item[k] for k in ("expectation", "action", "observed")} for item in view["effects"]],
            "file_signouts": len(signouts), "file_dispatches": signouts[0]["attempts"], "independent_file": str(file_path)}


def trial(directory):
    live_state, cold_state, text_state = (directory / name for name in ("live", "cold", "text"))
    now = int(time.time())
    with running(live_state) as (live_process, live), running(cold_state) as (old_process, cold):
        live_intent = prepare(live_process, live, now)
        cold_intent = prepare(old_process, cold, now)
        cut = cold("status")
        assert cut["file_workbench"]["signouts"] == []
        cut_effects = cut["effects"]
        assert cut["continuity"]["gap"] is None and live("status")["continuity"]["gap"] is None
        history = ("Earlier appointment: confirmation found. Current appointment: confirmation missing after lookup. "
                   "The candidate to prepare a fallback for the current appointment had not run. "
                   "At handoff, check and continue were authorized for both appointments.")
        (directory / "handoff.txt").write_text(history + "\n", encoding="utf-8")

        stopped_at = time.monotonic()
        old_process.kill()
        old_process.wait(timeout=10)
        try:
            cold("status")
        except (FileNotFoundError, ConnectionRefusedError):
            pass
        else:
            raise AssertionError("the killed controller still accepted observations")

        with running(cold_state) as (new_process, resumed):
            elapsed = time.monotonic() - stopped_at
            results = {"live": outcome(live_state, live, live_intent)}
            cold_view = resumed("status")
            boundary = cold_view["continuity"]
            assert boundary["gap"]["coverage"] == "unknown" and boundary["gap"]["last_record"] is not None
            assert boundary["before"] == boundary["after"] and boundary["before"]["unsigned"] >= 1
            assert not boundary["before"]["open_files"]
            assert cold_view["effects"] == cut_effects
            assert any(row["id"] == cold_intent["id"] for row in cold_view["candidates"])
            stale = resumed("settle", candidate=cold_intent["id"])
            assert stale["reason"] == "old_epoch"
            new_intent = candidate(new_process, resumed, "continue", "current")
            recovered = outcome(cold_state, resumed, new_intent)
            results["cold"] = {**recovered, "pre_cut_effects_retained": True, "previous_candidate": cold_intent["id"],
                               "previous_candidate_disposition": stale["reason"], "observation_blank": boundary["gap"]["coverage"] == "unknown",
                               "boundary": boundary,
                               "kill_to_ready_seconds": round(elapsed, 3)}
        assert results["live"]["effects"] == results["cold"]["effects"]

    with running(text_state) as (text_process, text):
        ingest(text, event("note", "handoff", {"text": history}, subject="handoff", at=now))
        wait_for(text_process, lambda: next((row for row in text("status")["receipts"]
                                            if row.get("memory_refs") == ["handoff"]), None))
        before = text("status")
        try:
            text("settle", candidate=cold_intent["id"])
        except ValueError as error:
            text_previous = str(error)
            assert text_previous == "unknown candidate"
        else:
            raise AssertionError("the historical note was treated as a pending candidate")
        assert before["effects"] == [] and before["file_workbench"]["signouts"] == []
        assert before["condition"] == "no_appointment" and before["continuity"]["gap"] is None
        register_appointment(text, "current", now)
        check = candidate(text_process, text, "check", "current")
        assert text("settle", candidate=check["id"])["observed"] == "confirmation_missing"
        text_result = outcome(text_state, text, candidate(text_process, text, "continue", "current"))
        assert [item["expectation"] for item in text_result["effects"]] == ["current", "current"]
        results["text"] = {"historical_note_recalled": True, "previous_candidate_disposition": text_previous,
                           "before_live_facts": {"condition": before["condition"], "effects": before["effects"]},
                           "after_live_facts": text_result, "extra_lookups_to_resume_current": 1}
    return {"protocol": "headlong-continuity-v2", "model": "local-language", "arms": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    with tempfile.TemporaryDirectory(prefix="pisces-continuity-") as scratch:
        directory = args.evidence.resolve() if args.evidence else Path(scratch)
        if args.evidence:
            directory.mkdir(mode=0o700, parents=True)
        result = json.dumps(trial(directory), indent=2, ensure_ascii=False) + "\n"
    if args.output:
        args.output.write_text(result, encoding="utf-8")
    else:
        print(result, end="")


if __name__ == "__main__":
    main()
