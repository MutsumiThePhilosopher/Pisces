"""Local GGUF implementation of Headlong's llm adapter ABI. Only run through the lab gate."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import socket
import sys


def options(argv):
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--model", required=True)
    parser.add_argument("--max-tokens", required=True, type=int)
    parser.add_argument("--system-prompt-file", type=Path)
    parser.add_argument("--no-stream", action="store_true")
    # shellm always supplies --effort and --thinking. These are provider
    # hints, not extra model steps. GGUF uses the same sampling in every arm.
    parser.add_argument("--effort")
    parser.add_argument("--thinking", nargs="?", const="requested")
    return parser.parse_args(argv)


def main():
    args = options(sys.argv[1:])
    if not (1 <= args.max_tokens <= 4096) or os.getenv("HOME") != "/trial/home":
        raise ValueError("trial configuration")
    if {n for _, n in socket.if_nameindex()} - {"lo"}:
        raise ValueError("network")
    import llama_cpp

    messages = json.load(sys.stdin)
    if not isinstance(messages, list) or not messages:
        raise ValueError("adapter messages")
    if args.system_prompt_file:
        messages.insert(0, {"role": "system", "content": args.system_prompt_file.read_text()})
    seed = int(os.environ["HEADLONG_H01_SEED"])
    engine = llama_cpp.Llama(model_path=os.environ["HEADLONG_H01_WEIGHTS"], seed=seed, n_ctx=32768,
                             n_gpu_layers=0, n_threads=2, n_threads_batch=2, verbose=False)
    result = engine.create_chat_completion(messages=messages, temperature=0.6, top_p=0.9,
                                           seed=seed, max_tokens=args.max_tokens, stream=False)
    usage = result["usage"]
    choice = result["choices"][0]
    content = choice["message"]["content"]
    if not isinstance(content, str) or not content or usage["completion_tokens"] > args.max_tokens:
        raise ValueError("adapter output")
    row = dict(in_tok=usage["prompt_tokens"], out_tok=usage["completion_tokens"],
               truncated=choice["finish_reason"] == "length",
               served_by="llama-cpp-python/"+llama_cpp.__version__, sampling_seed=seed)
    if os.environ.get("LLM_USAGE_FILE"):
        Path(os.environ["LLM_USAGE_FILE"]).write_text(json.dumps(row)+"\n")
    print(content)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        # Never pass model data, prompt text, paths or environment into native logs.
        print("local GGUF adapter failed", type(exc).__name__, file=sys.stderr)
        sys.exit(1)
