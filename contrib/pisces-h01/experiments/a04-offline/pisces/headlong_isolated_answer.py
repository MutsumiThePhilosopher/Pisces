"""Answer synthetic probes from stdin inside a fresh, tool-free process."""

from hashlib import blake2b
import json
from struct import Struct
import sys


STATE_BYTES = 4352
RECORD = Struct("<QQQI")
UNKNOWN = "unknown"


def fingerprint(text):
    return int.from_bytes(blake2b(text.encode("utf-8"), digest_size=8, person=b"Pisces-hear-v1").digest(), "little")


def _bounded_state(utterances):
    state = bytearray(STATE_BYTES)
    capacity = STATE_BYTES // RECORD.size
    for index, (topic, value, cause) in enumerate(utterances, start=1):
        RECORD.pack_into(state, ((index - 1) % capacity) * RECORD.size, fingerprint(topic), fingerprint(value),
                         fingerprint(cause) if cause else 0, index)
    return state.hex()


def _hearing_state(request):
    arm = request["arm"]
    state = request["state"]
    if arm == "zero":
        return {}
    if arm == "bounded":
        raw = bytes.fromhex(state)
        if len(raw) != STATE_BYTES:
            raise ValueError("wrong memory size")
        rows = RECORD.iter_unpack(raw[:STATE_BYTES // RECORD.size * RECORD.size])
        return {topic: (value, cause, order) for topic, value, cause, order in sorted(rows, key=lambda row: row[-1]) if order}
    # The text arms receive natural-language events, with or without truncation.
    return {
        fingerprint(words[1]): (fingerprint(words[3]), fingerprint(words[6]) if len(words) == 7 else 0, int(words[0]))
        for sentence in state.splitlines() if sentence and (words := sentence.split())
    }


def _hear(request):
    memory = _hearing_state(request)
    answers = []
    for question in request["questions"]:
        kind, topic, options = question
        row = memory.get(fingerprint(topic))
        answer = UNKNOWN
        if row is not None:
            if kind in ("fact", "cause"):
                value_hash, cause_hash, _ = row
                wanted = value_hash if kind == "fact" else cause_hash
                matches = [value for value in options if fingerprint(value) == wanted]
                if len(matches) == 1:
                    answer = matches[0]
            else:
                other = memory.get(fingerprint(options[0]))
                if other is not None:
                    answer = "before" if row[2] < other[2] else "after"
        answers.append(answer)
    return answers


def _plans(request):
    predictions = {}
    x = request["query"]["x"]
    if request["arm"] == "source":
        namespace = {}
        exec(compile(request["state"], "<permitted-source>", "exec"), namespace)
        forecast = namespace["quote"]
        for slot in request["query"]["menu"]:
            predictions[slot] = [forecast(x, mode, slot) - forecast(x, mode, "") for mode in ("target", "neighbor")]
        return _pick(predictions, request["query"]["delta"])
    if request["arm"] == "frozen":
        return {"prediction": {}, "selection": request["query"]["menu"][0], "matching_actions": None}
    x0, x1 = request["positions"]
    for slot, pairs in request["state"].items():
        prediction = []
        for values in pairs:
            left, right = values
            value = left + (right - left) * (x - x0) / (x1 - x0)
            prediction.append(value)
        predictions[slot] = prediction
    return _pick(predictions, request["query"]["delta"])


def _pick(predictions, delta):
    available = [slot for slot, (target, neighbor) in predictions.items() if target == delta and neighbor == 0]
    return {"prediction": predictions, "selection": available[0] if len(available) == 1 else UNKNOWN,
            "matching_actions": len(available)}


def _deny_tools(event, _args):
    if (event in {"open", "os.listdir", "os.scandir", "os.system", "os.exec", "os.posix_spawn",
                  "subprocess.Popen", "ctypes.dlopen"} or event.startswith("socket.")):
        raise PermissionError("answer process has no filesystem, process or socket tools")


def main():
    sys.addaudithook(_deny_tools)
    denied = False
    try:
        open("./source.txt", encoding="utf-8")
    except PermissionError:
        denied = True
    request = json.load(sys.stdin)
    answers = _hear(request) if request["task"] == "hearing" else _plans(request)
    print(json.dumps({"answers": answers, "source_read_denied": denied}, ensure_ascii=True))


if __name__ == "__main__":
    main()
