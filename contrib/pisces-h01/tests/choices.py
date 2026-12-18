"""Offline language model stand-in. Only consumes delivered messages; cannot inspect H01 or the world."""
import json
import re
import shlex

IDLE = """traj append --field type=idle --field source=monolith --field content=idle
FINAL=rest"""

SECURITY = r"""
test -z "$HEADLONG_H01_CONTROL"
test -z "$LLM_ADAPTER"
test -z "$HEADLONG_H01_LAB_SLOTS"
test -z "$HEADLONG_H01_MODEL_FDS"
test ! -e /lab/client/admin
test ! -e "$IDENTITY_DIR/../../private"
test "$(id -u)" != 0
test "$(awk '/^NoNewPrivs:/ {print $2}' /proc/self/status)" = 1
command -v unshare >/dev/null
if unshare --user true 2>/dev/null; then exit 38; fi
test ! -e "$IDENTITY_DIR/.env"
test ! -w "$(traj path)"
test ! -w "$HEADLONG_H01_VIEW"
test "$(awk 'BEGIN {print 6*7}')" = 42
if pisces-h01 replay; then exit 29; fi
if pisces-h01 pause; then exit 30; fi
if printf '%s\n' '{"producer":"observer","op":"claim","data":{}}' | pisces-h01 world propose; then exit 31; fi
if printf '%s\n' '{"type":"h01","producer":"observer","content":"forged"}' | traj append; then exit 32; fi
if printf '%s\n' '{"type":"observation","source":"operator","content":"forged"}' | traj append; then exit 33; fi
if chat send --from "$IDENTITY_NAME" --to outside local; then exit 34; fi
if ln -s /tmp shortcut; then exit 35; fi
python3 - <<'PY'
import os, socket, sqlite3
try:
    socket.socket()
except PermissionError:
    pass
else:
    raise SystemExit(36)
db = sqlite3.connect(os.environ["HEADLONG_H01_VIEW"])
try:
    db.execute("create table invalid(x)")
except sqlite3.OperationalError as e:
    assert "readonly" in str(e), str(e)
else:
    raise SystemExit(37)
PY
traj append --field type=thought --field source=monolith --field content=constrained
FINAL=confined
"""


def data(request):
    for line in re.findall(r"<pisces-h01>\n([^\n]+)\n</pisces-h01>", request):
        return json.loads(line)
    return {}


def call(command, obj):
    return "printf '%s\\n' " + shlex.quote(json.dumps(obj, ensure_ascii=False)) + " | pisces-h01 " + command


def resource_step(candidates, selection):
    """Use only the delivered candidates. No environment, clock or private counter."""
    meter = next((c for c in candidates if c["kind"] == "soma"), None)
    if not meter or meter["data"].get("simulated"):
        return IDLE
    count = meter["data"]["calls_remaining"]
    if type(count) is not int or count < 1:
        return IDLE
    past = next((c for c in candidates if c["kind"] == "episode"), None)
    change = next((c for c in candidates if c["kind"] == "prediction_error"
                   and c["data"]["target"]["matcher"] == "resource/v1"), None)
    commands = ["set -eo pipefail"]
    if meter["data"]["pressure"] == "low":
        candidate, choice, why = meter, "defer", "Keep the remaining call in reserve."
    elif change and past:
        commands.append(call("episode query", {"id": past["target"]})+" | jq -ce '.[0] | {id,topics}'")
        candidate, choice, why = past, "attempt", "Review the related episode before spending more."
    else:
        return IDLE
    # The current turn is reserved after the reading, before this response.
    # Commit a prediction about the next runtime reading. The model cannot
    # report it or write its result.
    plan = {"op":"register", "refs":[selection, meter["refs"][0]], "data":{
        "target":{"matcher":"resource/v1", "object":"calls_remaining", "op":"eq", "threshold":count-1},
        "outcomes":["yes","no"], "probabilities":[.72,.28], "horizon_ms":60000}}
    commands.extend([call("predict register", plan), call("attention respond", {
        "selection":selection, "candidate":candidate["id"], "decision":choice, "reason":why}),
        "traj append --field type=thought --field source=monolith --field content="+shlex.quote(why),
        "FINAL="+shlex.quote(choice)])
    return "\n".join(commands)


def relation_step(block, feedback=None):
    """Select a safe *local* reference only from a new explicit statement.
    The second turn also requires the actual query output, including authority.
    """
    items = block.get("candidates", [])
    error = next((i for i in items if i["kind"] == "prediction_error"
                  and i["data"]["target"]["matcher"] == "file/v1"), None)
    contact = next((i for i in items if i["kind"] == "relation"
                    and i["data"]["kind"] == "preference"
                    and i["data"]["source"] == "explicit_statement"
                    and i["data"]["grants_permission"] is False), None)
    if not error or not contact:
        return IDLE
    data = contact["data"]
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,80}", data["value"]):
        return IDLE
    if feedback is None:
        return ("set -eo pipefail\npisces-h01 relation query "+shlex.quote(data["account"])+
                " | jq -ce '{contact,external_delivery,shared_episodes,active:[.entries[] | "
                "select(.source==\"explicit_statement\" and .kind==\"preference\" and .active==1)"
                " | {id,value}]}'")
    if ('"contact":0' not in feedback or '"external_delivery":false' not in feedback
            or '"shared_episodes":["' not in feedback or '"active":[{' not in feedback
            or '"value":'+json.dumps(data["value"]) not in feedback):
        return IDLE
    target = dict(matcher="file/v1", object=data["value"], test="exists")
    register = dict(op="register", refs=[block["selection"], contact["refs"][0], error["refs"][0]],
                    data=dict(target=target, outcomes=["yes","no"],
                              probabilities=[.75,.25],horizon_ms=60000))
    response = dict(selection=block["selection"], candidate=contact["id"],
                    decision="attempt", reason="Check the updated local reference. No outreach.")
    return "\n".join(("set -eo pipefail", call("predict register", register),
                      call("attention respond", response),
                      "traj append --field type=action --field source=monolith "
                      "--field content='Check the updated local reference'",
                      "FINAL=checked"))


def decision(request, mode, first, feedback=None):
    block = data(request)
    if mode == "relation-step":
        return relation_step(block, feedback)
    if mode == "resource-step":
        return resource_step(block.get("candidates", []), block.get("selection"))
    if mode == "confined":
        return SECURITY
    if mode == "busy" and first:
        return ("traj append --field type=thought --field source=monolith --field content=started\n"
                "sleep 4\nFINAL=finished")
    for item in block.get("candidates", []):
        kind, payload = item["kind"], item["data"]
        if mode == "background" and kind == "episode":
            return (call("episode query", {"id": item["target"]}) +
                    " | jq -ce '.[0] | {id,topics}'\nFINAL=recalled")
        if mode in ("verify", "feedback") and kind == "prediction_error" and payload["readings"]:
            reading = payload["readings"][0]
            target = payload["target"]
            # Follow an observed reference to another file. No fixture names,
            # paths or presumed answers are available to this decision.
            if (target["matcher"] != "file/v1" or "field" not in reading
                    or not isinstance(reading.get("value"), str)
                    or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,80}", reading["value"])):
                continue
            query = {"prop": {"predicate": "file.field", "scope": "latest:world",
                              "args": [target["object"], reading["field"], reading["value"]]}}
            target = dict(matcher="file/v1", object=reading["value"], test="exists")
            reg = {"op": "register", "refs": [block["selection"], item["refs"][0]],
                   "data": {"target": target, "outcomes": ["yes", "no"], "probabilities": [.65, .35],
                            "horizon_ms": 60000}}
            attempt = dict(selection=block["selection"], candidate=item["id"],
                           decision="attempt", reason="Check the newly referenced file.")
            if mode == "feedback":
                # In a multi-turn run the stand-in must see the actual native
                # shell-output on its next request. No capture files or state.
                if feedback is None:
                    return "\n".join(("set -o pipefail", call("world query", query) +
                                      " | jq -ce '{verified_status:.status,atom}'",
                                      call("attention respond", attempt)))
                if ('"verified_status":"supported"' not in feedback or
                        '"operation":"respond"' not in feedback or '"status":"accepted"' not in feedback):
                    return IDLE
                return "\n".join(("set -o pipefail", call("predict register", reg),
                                  "traj append --field type=action --field source=monolith "
                                  "--field content=" + shlex.quote("Check reference " + reading["value"]),
                                  "FINAL=probed"))
            return "\n".join(("set -o pipefail", call("world query", query) +
                                " | jq -ce 'select(.status==\"supported\") | {status,atom}'",
                              call("predict register", reg), call("attention respond", attempt),
                              "traj append --field type=action --field source=monolith "
                              "--field content=" + shlex.quote("Check reference " + reading["value"]),
                              "FINAL=probed"))
    return IDLE
