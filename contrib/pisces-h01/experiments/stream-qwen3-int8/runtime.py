import argparse
import json
import math
import os
import sys
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

# Apply limits before loading native libraries with their own thread pools.
for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[variable] = "4"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["HF_HUB_OFFLINE"] = "1"

import torch
from safetensors import safe_open
from torch import nn
from torch.ao.nn.quantized.dynamic import Linear
from transformers import AutoTokenizer


class Int8Embedding(nn.Module):
    def __init__(self, weights, scales):
        super().__init__()
        self.register_buffer("weight", weights)
        self.register_buffer("scales", scales)

    def forward(self, indices):
        return self.weight[indices].float() * self.scales[indices].unsqueeze(-1)


def load_model(root):
    from upstream.modeling_qwen3 import Qwen3ForCausalLM, Qwen3MedusaConfig

    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if manifest["format"] != "stream-qwen3-rowwise-int8-v1":
        raise ValueError("Unsupported INT8 package format")
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    engines = torch.backends.quantized.supported_engines
    backend = next((engine for engine in ("fbgemm", "onednn") if engine in engines), None)
    if backend is None:
        raise RuntimeError("This CPU PyTorch build requires FBGEMM or oneDNN INT8 support")
    torch.backends.quantized.engine = backend
    config = Qwen3MedusaConfig.from_pretrained(root / "upstream", local_files_only=True)
    with torch.device("meta"):
        model = Qwen3ForCausalLM(config)
    model.model.rotary_emb = type(model.model.rotary_emb)(config=config, device="cpu")
    missing = set(dict(model.named_parameters()))
    for shard in manifest["shards"]:
        path = root / shard["file"]
        if path.stat().st_size != shard["bytes"]:
            raise ValueError(f"Invalid shard length: {path}")
        with safe_open(path, framework="pt", device="cpu") as tensors:
            for name in tensors.keys():
                if name.endswith(".scale"):
                    continue
                missing.remove(name)
                module_path, param = name.rsplit(".", 1)
                module = model.get_submodule(module_path)
                weight = tensors.get_tensor(name)
                expected = getattr(module, param)
                if weight.shape != expected.shape:
                    raise ValueError(f"Invalid shape for {name}: {list(weight.shape)}")
                if weight.dtype == torch.int8:
                    scales = tensors.get_tensor(f"{name}.scale")
                    if isinstance(module, nn.Embedding):
                        replacement = Int8Embedding(weight, scales)
                    elif isinstance(module, nn.Linear) and module.bias is None:
                        quantized = torch._make_per_channel_quantized_tensor(
                            weight, scales, torch.zeros(len(scales), dtype=torch.long), 0
                        )
                        # Avoid allocating a redundant full-width FP32 weight during packing.
                        replacement = Linear(1, 1, bias_=False)
                        replacement.in_features = module.in_features
                        replacement.out_features = module.out_features
                        replacement.set_weight_bias(quantized, None)
                        del quantized
                    else:
                        raise TypeError(f"Unsupported quantized parameter: {name}")
                    parent, child = module_path.rsplit(".", 1) if "." in module_path else ("", module_path)
                    setattr(model.get_submodule(parent), child, replacement)
                else:
                    setattr(module, param, nn.Parameter(weight.float(), requires_grad=False))
    if missing or any(buffer.is_meta for buffer in model.buffers()):
        raise ValueError(f"Incomplete model load. Missing parameters: {sorted(missing)}")
    return model.eval()


class RowCache:
    """Hold complete rows in a ring. Keys already carry their absolute RoPE positions."""

    def __init__(self, layers, rows, channels, silence):
        self.layers = [None] * layers
        self.channels = channels
        self.capacity = rows * channels
        self.silence = silence
        self.seen = 0
        self.positions = torch.empty(self.capacity, dtype=torch.long)
        self.tokens = torch.empty_like(self.positions)
        self.slots = torch.arange(self.capacity)

    def prepare(self, tokens):
        start = self.seen % self.capacity
        count = tokens.numel()
        stop = start + count
        if count == 0 or count % self.channels or stop > self.capacity:
            raise ValueError("Cache updates must contain complete rows within the ring")
        self.write_slice = slice(start, stop)
        self.used = min(self.seen + count, self.capacity)
        position = self.slots[:count] + self.seen
        self.positions[self.write_slice] = position
        self.tokens[self.write_slice] = tokens
        query_rows = position // self.channels
        allowed = (self.positions[None, :self.used] // self.channels < query_rows[:, None])
        allowed &= self.tokens[None, :self.used] != self.silence
        allowed |= self.slots[None, :self.used] == self.slots[self.write_slice, None]
        return allowed[None, None], query_rows[None]

    def update(self, keys, values, layer_idx, cache_kwargs=None):
        if self.layers[layer_idx] is None:
            shape = (*keys.shape[:-2], self.capacity, keys.shape[-1])
            self.layers[layer_idx] = (keys.new_empty(shape), values.new_empty(shape))
        cached_keys, cached_values = self.layers[layer_idx]
        cached_keys[..., self.write_slice, :].copy_(keys)
        cached_values[..., self.write_slice, :].copy_(values)
        return cached_keys[..., :self.used, :], cached_values[..., :self.used, :]


class Stream:
    def __init__(self, model, tokenizer, rows, temperature, *, channels=None):
        from upstream import stream_inference

        self.model = model
        self.tokenizer = tokenizer
        self.upstream = stream_inference
        self.channels = model.config.num_channels if channels is None else channels
        if not 2 <= self.channels <= model.config.num_channels:
            raise ValueError("Select at least User and Output, within the trained channel layout.")
        self.silence = self.upstream.detect_silence_token(tokenizer)
        self.temperature = temperature
        self.window = rows
        self.cache = RowCache(model.config.num_hidden_layers, rows, self.channels, self.silence)
        self.queue = deque()
        self.pending = None
        self.after_input = None
        self.cursor = 0
        self.channel_ids = torch.arange(self.channels)[None]

    def submit(self, text):
        if not isinstance(text, str) or len(text) > 8192:
            raise ValueError("text must be a string of at most 8192 characters")
        tokens = self.upstream._tokenize_user(self.tokenizer, text)
        if len(tokens) + len(self.queue) > self.window:
            raise ValueError("Queued input would exceed the context window")
        self.queue.extend(tokens)

    def forward(self, rows):
        ids = torch.tensor([rows], dtype=torch.long)
        mask, positions = self.cache.prepare(ids[0])
        outputs = self.model(
            input_ids=ids, position_ids=positions,
            channel_ids=self.channel_ids.repeat(1, len(rows) // self.channels),
            attention_mask={"full_attention": mask}, use_cache=True,
            past_key_values=self.cache, cache_position=positions[0],
            logits_to_keep=self.channels,
        )
        self.cache.seen += len(rows)
        return outputs.logits[0]

    def sample(self, logits):
        return [self.silence] + [
            self.upstream.sample_top_p(channel, self.temperature, top_p=0.95, top_k=20)
            for channel in logits[1:]
        ]

    @torch.inference_mode()
    def step(self):
        if self.pending is None:
            header = self.upstream.build_system_prompt_prefill(
                self.tokenizer, self.silence, self.channels
            )
            self.pending = self.sample(self.forward([token for row in header for token in row]))
        current = self.pending
        current[0] = self.queue.popleft() if self.queue else self.silence
        if current[0] != self.silence:
            self.after_input = 0
        elif self.after_input is not None:
            self.after_input = min(self.after_input + 1, 5)
        logits = self.forward(current)
        if self.after_input is not None:
            logits[1, self.silence] -= self.after_input
        self.pending = self.sample(logits)
        self.cursor += 1
        return current

    def status(self):
        return {
            "row": self.cursor, "cached_rows": min(self.cache.seen // self.channels, self.window),
            "window_rows": self.window, "queued_user_tokens": len(self.queue),
            "channels": self.upstream.CHANNELS[:self.channels],
            "int8_backend": torch.backends.quantized.engine,
        }


def serve(stream, port):
    class Handler(BaseHTTPRequestHandler):
        def setup(self):
            super().setup()
            self.connection.settimeout(15)

        def send_json(self, status, payload):
            data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/health":
                self.send_json(200, stream.status())
            else:
                self.send_json(404, {"error": "Unknown route"})

        def do_POST(self):
            if self.path != "/step":
                self.send_json(404, {"error": "Unknown route"})
                return
            try:
                length = int(self.headers.get("Content-Length", 0))
                if not 1 <= length <= 32768:
                    raise ValueError("Content-Length must be between 1 and 32768")
                request = json.loads(self.rfile.read(length))
                if not isinstance(request, dict):
                    raise ValueError("Expected a JSON object")
                count = request.get("rows", 1)
                if type(count) is not int or not 1 <= count <= 32:
                    raise ValueError("rows must be an integer between 1 and 32")
                stream.submit(request.get("text", ""))
            except (UnicodeError, ValueError) as exc:
                self.send_json(400, {"error": str(exc)})
                return
            try:
                rows = [stream.step() for _ in range(count)]
            except Exception as exc:
                raise SystemExit(f"Inference failed, restarting session: {exc}") from exc
            output_ids = [row[1] for row in rows if row[1] != stream.silence]
            self.send_json(200, {
                **stream.status(), "rows": rows, "output": stream.tokenizer.decode(output_ids),
            })

    with HTTPServer(("127.0.0.1", port), Handler) as server:
        print(f"ready http://127.0.0.1:{server.server_port}", file=sys.stderr, flush=True)
        server.serve_forever()


def main():
    parser = argparse.ArgumentParser(description="Run all ten Stream-Qwen3 streams on CPU.")
    parser.add_argument("mode", choices=("run", "serve"))
    parser.add_argument("--model", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--window-rows", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--rows", type=int, default=0, help="Local run limit. 0 runs continuously.")
    parser.add_argument("--text", default="", help="Initial user text for local runs.")
    parser.add_argument("--tick", type=float, default=0, help="Minimum seconds between local rows.")
    parser.add_argument("--port", type=int, default=8768)
    args = parser.parse_args()
    if not 16 <= args.window_rows <= 512 or args.rows < 0:
        parser.error("Require 16–512 context rows and a nonnegative run limit.")
    if any(not math.isfinite(value) or value < 0 for value in (args.temperature, args.tick)):
        parser.error("Temperature and tick must be finite and nonnegative.")
    root = args.model.resolve()
    sys.path.insert(0, str(root))
    model = load_model(root)
    tokenizer = AutoTokenizer.from_pretrained(root / "upstream", local_files_only=True)
    stream = Stream(model, tokenizer, args.window_rows, args.temperature)
    if args.mode == "serve":
        serve(stream, args.port)
        return
    stream.submit(args.text)
    print(json.dumps(stream.status()), file=sys.stderr, flush=True)
    while args.rows == 0 or stream.cursor < args.rows:
        start = time.monotonic()
        tokens = stream.step()
        print(json.dumps({**stream.status(), "tokens": tokens}), flush=True)
        time.sleep(max(0, args.tick - (time.monotonic() - start)))


if __name__ == "__main__":
    main()
