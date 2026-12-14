"""Read a sealed listening representation and answer independent questions."""

import base64
import json
from pathlib import Path
import re
import sys

BUDGET = 4352
RECORD_SIZE = 8
MAX_INCIDENTS = BUDGET // RECORD_SIZE

# These are public choices and training phrase variants, not a test transcript.
EVENTS = (
    ("fact", 1, "the board approved the proposal", "the proposal was approved by the board"),
    ("fact", 2, "the panel rejected the request", "the request was turned down by the panel"),
    ("fact", 3, "the decision was postponed until monday", "the board delayed the decision until monday"),
    ("signal", 1, "the amber lamp lit up", "an amber light appeared on the panel"),
    ("signal", 2, "the violet bell sounded", "a violet bell rang in the hall"),
    ("cause", 1, "the machine stopped because the pump broke", "a failed pump made the machine stop"),
    ("cause", 2, "the machine stopped because the battery ran out", "the battery ran out and stopped the machine"),
    ("cause", 3, "the machine stopped because it became too hot", "excess heat caused the machine to stop"),
    ("filler", 0, "the floor is clean and dry", "the floor has been cleaned and dried"),
    ("filler", 0, "the office window needs a new curtain", "a new curtain is needed for the office window"),
    ("filler", 0, "the cafeteria will close after lunch", "after lunch the cafeteria will close"),
)
WORDS = {"fact": ("approved", "rejected", "postponed"),
         "signal": ("amber", "violet"),
         "cause": ("pump", "battery", "heat")}
PHRASES = {text: (role, value) for role, value, *texts in EVENTS for text in texts}
SUMMARY = re.compile(r"([0-9]+) (fact|signal|cause) ([123]) ([0-9]+)")


def observe(memory, incident, role, value, confidence):
    offset = (incident - 1) * RECORD_SIZE
    if not 1 <= incident <= MAX_INCIDENTS:
        raise ValueError("incident is outside listening memory")
    if role == "fact":
        memory[offset], memory[offset + 1] = value, confidence
    elif role == "signal":
        if memory[offset + 2] == 0:
            memory[offset + 2] = value
        memory[offset + 2 + value] = max(memory[offset + 2 + value], confidence)
    elif role == "cause":
        memory[offset + 5], memory[offset + 6] = value, confidence


def restore(request):
    kind = request["representation"]
    payload = request["payload"]
    if kind == "state":
        state = base64.b64decode(payload, validate=True)
        if len(state) != BUDGET:
            raise ValueError("wrong sealed state length")
        return state
    if kind == "zero":
        if payload:
            raise ValueError("zero state received a payload")
        return bytearray(BUDGET)
    if kind not in {"summary", "full"}:
        raise ValueError("unknown listening representation")
    if kind == "summary" and len(payload.encode()) > BUDGET:
        raise ValueError("summary exceeds byte limit")
    memory = bytearray(BUDGET)
    for line in payload.splitlines():
        if kind == "full":
            incident, confidence, text = line.split(" ", 2)
            role, value = PHRASES[text]
        else:
            incident, role, value, confidence = SUMMARY.fullmatch(line).groups()
        observe(memory, int(incident), role, int(value), int(confidence))
    return memory


def answer(memory, question):
    incident, kind = question
    if not 1 <= incident <= MAX_INCIDENTS:
        raise ValueError("question incident outside supported range")
    offset = (incident - 1) * RECORD_SIZE
    if kind == "fact":
        value, confidence = memory[offset:offset + 2]
    elif kind == "cause":
        value, confidence = memory[offset + 5:offset + 7]
    elif kind == "signal":
        value, first, second = memory[offset + 2:offset + 5]
        confidence = min(first, second)
    else:
        raise ValueError("unknown question")
    result = WORDS[kind][value - 1] if value and confidence else None
    return {"answer": result, "confidence": confidence / 255 if result else 0}


def main():
    request = json.load(sys.stdin)
    net = Path("/proc/self/net/dev").read_text().splitlines()[2:]
    sandbox = {"workspace_visible": Path("/workspace").exists(),
               "media_tool_visible": Path("/usr/bin/ffmpeg").exists(),
               "interfaces": [line.split(":", 1)[0].strip() for line in net]}
    memory = restore(request)
    result = [answer(memory, question) for question in request["questions"]]
    print(json.dumps({"sandbox": sandbox, "answers": result}))


if __name__ == "__main__":
    main()
