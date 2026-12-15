"""One bounded deliberation per Headlong wake."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from cancellable import DeliberationCancelled, completion
from ledger import encode
from prediction import action_costs
from runtime import BIN, PROFILE, command, request
from timing import defer_for_timing

TRIGGERS = {"manual-trigger": "startup", "monolith-wake": "timer", "pisces-inbox": "inbox"}


def attention(snapshot):
    situation = {
        "no_appointment": "Quiet workbench. No pending appointment or current work.",
        "future": "Pending appointment is still ahead. Wait until its deadline.",
        "unknown_source": "Deadline elapsed but the calendar is offline. Confirmation remains unknown.",
        "overdue": "Expected confirmation is late. The calendar is healthy and ready for a lookup.",
        "overdue_checked": "The lookup returned no confirmation. Prepare a fallback for the pending work.",
    }[snapshot["condition"]]
    notes = snapshot["notes"]
    broadcasts = [{"source": "calendar", "text": situation}]
    if notes:
        message = ("Recall one earlier experience from the journal." if len(notes) == 1
                   else "Connect two previous experiences from the journal to find a relationship.")
        broadcasts.append({"source": "journal", "text": message, "refs": [note["id"] for note in notes]})
    return broadcasts


def scripted(snapshot):
    for action in ("check", "continue"):
        if action in snapshot["options"]:
            return action
    if snapshot["condition"] == "no_appointment" and snapshot["notes"]:
        return "associate" if len(snapshot["notes"]) >= 2 else "reflect"
    return "rest"


def local_model(snapshot, broadcasts, active=None):
    # The checked-in adapter is fixed, reads only messages and its own examples,
    # and emits one enum. It has no code execution or provider fallback path.
    with tempfile.TemporaryDirectory(prefix="pisces-llm-") as directory:
        env = {
            "PATH": f"{BIN}:{os.defpath}", "LANG": "C.UTF-8", "HOME": directory,
            "HEADLONG_HOME": directory, "TMPDIR": directory,
            "LLM_ADAPTER": str(PROFILE / "language_model.py"), "PISCES_PYTHON": sys.executable,
            "LLM_MAX_TIME": "15", "LLM_RETRIES": "0",
        }
        context_env = {"PATH": env["PATH"], "LANG": "C.UTF-8", "TRAJ_DIR": os.environ["TRAJ_DIR"],
                       "TRAJ_ID": os.environ["TRAJ_ID"]}
        messages = json.loads(command([BIN / "context", "--head", "0", "--tail", "5",
                                       "--max-bytes", "2600"], env=context_env))
        messages.append({"role": "user", "content": encode({
            "available": snapshot["options"], "broadcasts": broadcasts, "journal": snapshot["notes"],
        })})
        payload = Path(directory) / "messages.json"
        payload.write_text(encode(messages), encoding="utf-8")
        argv = [
            BIN / "llm", "--provider", "adapter", "--model", "pisces-token-model", "--no-stream",
            "--max-tokens", "24", "--messages-file", payload,
        ]
        if active is None:
            raw = command(argv, env=env, cwd=directory)
        else:
            env["_LLM_SHARED_PROCESS_GROUP"] = "1"
            raw = completion(argv, env=env, cwd=directory, active=active)
        answer = json.loads(raw)
    if not isinstance(answer, dict) or answer.keys() != {"action"} or answer["action"] not in snapshot["options"]:
        raise ValueError("language-model output is outside the decision vocabulary")
    return answer["action"]


def decision_for(snapshot, model, active=None):
    if model not in ("script","local-language"):
        raise ValueError("neural deliberation belongs to the current controller")
    if "inquiry" in snapshot and "workspace" not in snapshot:
        return {"action": "explore", "model": model, "reason": "Test a local forecast against settled outcomes."}
    if "recollection" in snapshot:
        memory = snapshot["recollection"]
        if "follow" in memory:
            return {"action": "associate", "model": model,
                    "reason": "Compare my local review with a report received later."}
        if "review" in memory:
            return {"action": "associate", "model": model,
                    "reason": "Compare what I missed at check time with the confirmation I received later."}
        linked = len(memory["refs"]) > 1
        return {"action": "associate" if linked else "reflect", "model": model,
                "reason": "Compare prior outcomes for this subject." if linked else "Review a settled local decision."}
    if "workspace" in snapshot:
        winner = snapshot["workspace"]["broadcast"][0]
        return {"action": winner["action"], "model": model, "reason": f"Consumed {winner['source']} broadcast."}
    if "research" in snapshot["options"] and not snapshot["notes"]:
        return {"action":"research","model":model,"reason":"Review one bounded unit of local evidence."}
    if "check" in snapshot["options"] and defer_for_timing(snapshot.get("timing")):
        return {"action": "rest", "model": model, "reason": "Earlier visible arrival times support waiting for the next review."}
    estimates = action_costs(snapshot["forecasts"]) if snapshot["policy"] == "value" else {}
    if estimates:
        action = min(estimates, key=estimates.get)
        reason = ("Lowest estimated cost over three simulated opportunities."
                  if snapshot["forecasts"]["check"].get("horizon") == 3
                  else "Lowest estimated cost at this simulated deadline.")
        return {"action": action, "model": model, "reason": reason}
    broadcasts = attention(snapshot)
    # The older token adapter does not have a research class.
    available = [x for x in snapshot["options"] if x!="research"]
    action = (local_model(snapshot | {"options":available}, broadcasts, active)
              if model == "local-language" else scripted(snapshot))
    source = "journal" if action in {"reflect", "associate"} else "calendar"
    reason = next((item["text"] for item in broadcasts if item["source"] == source), snapshot["condition"])
    return {"action": action, "model": model, "reason": reason}


def main():
    dispatch = json.load(sys.stdin)
    trigger = TRIGGERS.get(dispatch["type"])
    if not trigger:
        return
    path = Path(os.environ["IDENTITY_DIR"]) / "control.sock"
    if os.environ["PISCES_MODEL"]=="n02":
        request(path,{"command":"consider","trigger":trigger})
        return
    response = request(path, {"command": "snapshot", "trigger": trigger})
    ticket, snapshot = response["ticket"], response["snapshot"]

    def active():
        return request(path, {"command": "ticket_status", "ticket": ticket}, timeout=2)["active"]

    activity_check = active if os.environ.get("PISCES_INTERRUPT") == "early" else None
    try:
        decision = decision_for(snapshot, os.environ["PISCES_MODEL"], activity_check)
    except DeliberationCancelled:
        request(path, {"command": "cancelled", "ticket": ticket})
        return
    except (ValueError, OSError, subprocess.SubprocessError):
        request(path, {"command": "model_error", "ticket": ticket})
        return
    request(path, {"command": "propose", "ticket": ticket, "decision": decision})


if __name__ == "__main__":
    main()
