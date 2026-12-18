#!/usr/bin/env python3
"""Offline adapter for bin/llm. Only ever run in a disposable synthetic HOME."""
import json
import os
from pathlib import Path
import sys
import time

msgs = json.load(sys.stdin)
req = "\n".join(str(m["content"]) for m in msgs)
sys_prompt = ""
if "--system-prompt-file" in sys.argv:
    sys_prompt = Path(sys.argv[sys.argv.index("--system-prompt-file") + 1]).read_text()

if "Analyze the context and goal of this shellm run." in req:
    role = "summary"
    reply = '{"tldr":"Offline run","full_summary":null}'
elif "Choose ONE function for this wakeup" in req:
    role = "monolith"
    reply = """```bash
traj append --field type=idle --field source=monolith --field content=idle
FINAL=rest
```"""
elif "reply" in sys_prompt.lower():
    role = "responder"
    reply = "Local receipt."
else:
    role = "auxiliary"
    reply = "Local note."
capture = Path(os.environ["OFFLINE_CAPTURE"])
assert capture.is_dir() and capture.parent == Path(os.environ["HOME"])
reqfile = capture / f"{time.time_ns()}-{role}.json"
reqfile.write_text(json.dumps({"role": role, "messages": msgs, "system": sys_prompt,
                               "run": os.environ.get("LLM_RUN_ID"), "answer": reply}))
print(reply)
