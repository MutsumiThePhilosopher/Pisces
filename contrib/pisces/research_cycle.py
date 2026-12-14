"""One bounded research cycle; completed records suppress duplicate work."""

import argparse
import hashlib
import json
from pathlib import Path

from research_audio import ROOT, question, search
from research_trial import admitted, run
from research_followup import followup


def investigate(folder, online=False):
    def save(name, data):
        path = folder / name
        with path.open("x") as out:
            json.dump(data, out, indent=2)
            out.write("\n")

    source = (ROOT / "evidence/sound-validation.json").read_bytes()
    key = hashlib.sha256(source).hexdigest()
    folder = folder / key
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "outcome.json").exists():
        return {"status": "already_studied", "evidence": key}
    topic = question(json.loads(source)["0.94"]["results"])
    if topic is None:
        return {"status": "no_gap"}
    if not (folder / "question.json").exists():
        save("question.json", topic)
    if (folder / "search.json").exists():
        record = json.loads((folder / "search.json").read_text())
    elif online:
        record = {"gap": topic, "search": search(topic)}
        if record["search"]["sources"]:
            save("search.json", record)
    else:
        record = json.loads((ROOT / "evidence/research-search.json").read_text())
    if record["gap"] != topic or not admitted(record):
        return {"status": "unresolved", "question": topic}
    if (folder / "trial.json").exists():
        trial = json.loads((folder / "trial.json").read_text())
    else:
        trial = run(record)
        save("trial.json", trial)
    check = followup(trial, record)
    outcome = {"evidence": key, "gap": topic, "sources": record["search"]["ranked"],
               "decision": trial["validated"], "followup": check}
    save("outcome.json", outcome)
    return outcome


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--memory", type=Path, required=True)
    parser.add_argument("--online", action="store_true")
    args = parser.parse_args()
    print(json.dumps(investigate(args.memory, args.online), indent=2))
