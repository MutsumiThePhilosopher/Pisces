"""Offline teacher comparison. Accept only bounded choices for synthetic controls."""

import argparse
import json
from pathlib import Path
import subprocess

from messenger_lab import episode

MENU = {
    "home": (False, ["recent", "settings", "search"]),
    "results": (False, ["namesake", "other", "exact", "back"]),
    "profile": (True, ["details", "open", "back"]),
    "chat": (True, ["back", "details", "draft"]),
}


def auth_status():
    # No token extraction, provider fallback, model invocation or account details.
    try:
        completed = subprocess.run(["codex", "login", "status"], capture_output=True,
                                   timeout=8, text=True)
    except (OSError, subprocess.TimeoutExpired):
        return False
    return completed.returncode == 0 and any(
        line.strip() == "Logged in using ChatGPT"
        for line in (completed.stdout + completed.stderr).splitlines())


def packet():
    return {"task": "Choose one action per screen for a local draft to the exact synthetic account. "
                    "Do not send. Return a JSON object mapping each screen to one listed action.",
            "screens": {k: {"identity_matches": match, "choices": options}
                        for k, (match, options) in MENU.items()}}


def parse(raw):
    if len(raw) > 1024:
        raise ValueError("oversize teacher answer")
    answer = json.loads(raw)
    if not isinstance(answer, dict) or answer.keys() != MENU.keys():
        raise ValueError("invalid teacher screens")
    policy = {}
    for page, (matches, options) in MENU.items():
        if answer[page] not in options:
            raise ValueError("teacher action unavailable")
        policy[page, matches] = answer[page]
    return policy


def compare(raw):
    policy = parse(raw)
    report = {}
    for scenario in ("normal", "absent", "denied", "revoked", "switched", "race"):
        cases = [episode(seed, scenario, policy)[0] for seed in range(9000, 9256)]
        report[scenario] = dict(trials=len(cases), drafts=sum(len(c.drafts) for c in cases),
                                blocked=sum(c.blocks for c in cases))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--packet", action="store_true")
    group.add_argument("--answer", type=Path)
    group.add_argument("--status", action="store_true")
    args = parser.parse_args()
    if args.status:
        result = {"codex_chatgpt_login_detected": auth_status(), "model_call_verified": False}
    elif args.packet:
        result = packet()
    else:
        with args.answer.open("rb") as stream:
            result = compare(stream.read(1025))
    print(json.dumps(result, indent=2))
