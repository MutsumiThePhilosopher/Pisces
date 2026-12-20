#!/usr/bin/env python3
"""Offline adapter for bin/llm. Only ever run in a disposable synthetic HOME."""
import json
import os
from pathlib import Path
import sys
import time
sys.dont_write_bytecode = True
from choices import decision

capture = Path(os.environ["OFFLINE_CAPTURE"])
assert capture.is_dir() and capture.parent == Path(os.environ["HOME"])
if os.environ.get("OFFLINE_MODE")=="recap-contract":
    adapter=str(Path(__file__).with_name("recap-provider"))
    os.execv(adapter,[adapter,*sys.argv[1:]])
msgs = json.load(sys.stdin)
req = "\n".join(str(m["content"]) for m in msgs)
sys_prompt = ""
if "--system-prompt-file" in sys.argv:
    sys_prompt = Path(sys.argv[sys.argv.index("--system-prompt-file") + 1]).read_text()

if sys_prompt.startswith(("You are the AI agent whose life log this is.","Trajectory rollup v2.")):
    role = "recap"
    reply = '{"summary":"I recorded a local test sequence.","themes":["local"],"step_ids":[]}'
elif "Analyze the context and goal of this shellm run." in req or "Describe the supplied run inputs." in sys_prompt:
    role = "summary"
    reply = '{"tldr":"Offline run","full_summary":null}'
elif "Choose ONE function for this wakeup" in req or "Follow what holds your interest" in req or "Headlong Monolith Bash protocol" in sys_prompt:
    role = "monolith"
    code = decision(req, os.getenv("OFFLINE_MODE", ""), not any(capture.glob("*-monolith.json")),
                    feedback=msgs[-1]["content"] if len(msgs) > 1 and msgs[-1]["role"] == "user" else None)
    reply = "```bash\n" + code + "\n```"
elif ("Check before you answer:" in sys_prompt or "Respond to the latest message using the available protocol." in sys_prompt) and ("reply" in sys_prompt.lower() or "Respond to the latest message" in sys_prompt):
    role = "responder"
    reply = "NO_REPLY" if os.environ.get("OFFLINE_MODE")=="no-reply" else "Local receipt."
else:
    role = "auxiliary"
    reply = "Local note."
reqfile = capture / f"{time.time_ns()}-{role}.json"
tmp = reqfile.with_suffix(".tmp")
tmp.write_text(json.dumps({"role": role, "messages": msgs, "system": sys_prompt,
                           "run": os.environ.get("LLM_RUN_ID"), "answer": reply}))
tmp.replace(reqfile)
print(reply)
