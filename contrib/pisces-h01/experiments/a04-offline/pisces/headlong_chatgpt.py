"""Headlong native llm adapter backed by the existing Codex ChatGPT login."""

import argparse
import json
import os
from pathlib import Path
import re
import sys
from threading import Event

from .semantic import SemanticError, chatgpt_text
from .storage import encode


INPUT_BYTES = 64 * 1024
EFFORTS = {"minimal", "low", "medium", "high", "xhigh"}


def _messages(stream):
    raw = stream.read(INPUT_BYTES + 1)
    if len(raw) > INPUT_BYTES:
        raise ValueError("Headlong 消息超过 64 KiB")
    messages = json.loads(raw)
    if not isinstance(messages, list) or not messages or len(messages) > 128:
        raise ValueError("Headlong 需要一个非空消息列表")
    visible = []
    for item in messages:
        if (not isinstance(item, dict) or item.get("role") not in ("system", "developer", "user", "assistant")
                or not isinstance(item.get("content"), str)):
            raise ValueError("Headlong ChatGPT 适配器只接收文本消息")
        visible.append({"role": item["role"], "content": item["content"]})
    return visible


def _system(path):
    if path is None:
        return ""
    with path.open("rb") as stream:
        data = stream.read(INPUT_BYTES + 1)
    if len(data) > INPUT_BYTES:
        raise ValueError("系统提示超过 64 KiB")
    return data.decode("utf-8")


def main():
    parser = argparse.ArgumentParser(description="Headlong adapter for Sign in with ChatGPT")
    parser.add_argument("--model", required=True)
    parser.add_argument("--max-tokens", type=int, required=True)
    parser.add_argument("--system-prompt-file", type=Path)
    parser.add_argument("--effort", choices=sorted(EFFORTS))
    parser.add_argument("--thinking", nargs="?", const="medium", choices=sorted(EFFORTS))
    parser.add_argument("--no-stream", action="store_true")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,79}", args.model):
        parser.error("模型名称格式无效")
    if not 1 <= args.max_tokens <= 16384:
        parser.error("--max-tokens 必须在 1 至 16384 之间")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    try:
        messages = _messages(sys.stdin.buffer)
        system = _system(args.system_prompt_file)
        timeout = int(os.environ.get("PISCES_HEADLONG_TIMEOUT", "55"))
        if not 5 <= timeout <= 120:
            raise ValueError("PISCES_HEADLONG_TIMEOUT 必须在 5 至 120 秒之间")
        prompt = (
            "You are answering a Headlong completion request. Read the following conversation as text. "
            "Follow the supplied system guidance and respond to the user's latest message with the "
            "requested format. Do not call tools, inspect files, or send anything outside this response. "
            f"Aim to keep the answer within {args.max_tokens} output tokens. "
            "Return the entire answer as the text field of the response object.\n"
            + encode({"system": system, "messages": messages})
        )
        model = None if args.model in {"chatgpt", "codex"} else args.model
        answer = chatgpt_text(prompt, Event(), timeout, model, effort=args.effort or args.thinking)
        print(answer)
    except (OSError, RuntimeError, ValueError) as error:
        message = str(error).splitlines()[0]
        print(f"headlong-chatgpt: {message}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
