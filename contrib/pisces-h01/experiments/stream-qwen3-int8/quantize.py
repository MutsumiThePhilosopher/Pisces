import argparse
import hashlib
import json
import shutil
import tempfile
from collections import defaultdict
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file


REPO = "JonasGeiping/stream-qwen3-8b"
REVISION = "54c7451bfcccecc233fad91affa68563d1de9d66"
SOURCE_SHA256 = {
    "model-00001-of-00004.safetensors": "f5229e987a2209edfe860762763fd0fede9c4ee18372ffc336301bc0f747362a",
    "model-00002-of-00004.safetensors": "ca66a576dcd7750d948c78bf4bbb735eed35d6b3dbb513164169fc705520845c",
    "model-00003-of-00004.safetensors": "89d3d6b29e9b6a19e8e6a88a4c58abea13eddd8717f956971b6d03d9a636b893",
    "model-00004-of-00004.safetensors": "a1acc7abb538bf0bc587cb9d6f4e62b088d42c43f22c80ce11f5e1996b052c34",
    "tokenizer.json": "be75606093db2094d7cd20f3c2f385c212750648bd6ea4fb2bf507a6a4c55506",
}
MODEL_FILES = (
    "README.md", "config.json", "configuration_qwen3.py", "modeling_qwen3.py",
    "role_gating.py", "sdpa_attention.py", "stream_inference.py",
    "tokenizer.json", "tokenizer_config.json", "chat_template.jinja",
)
FORMAT = "stream-qwen3-rowwise-int8-v1"


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def quantize_rows(tensor):
    out_features, _ = tensor.shape
    weights = torch.empty_like(tensor, dtype=torch.int8)
    scales = torch.empty(out_features, dtype=torch.float32)
    for start in range(0, out_features, 1024):
        rows = tensor[start:start + 1024].float()
        lower, upper = torch.aminmax(rows, dim=1)
        scale = torch.maximum(lower.abs(), upper.abs()) / 127
        scale.masked_fill_(scale == 0, 1)
        if not scale.isfinite().all():
            raise ValueError("The source tensor contains non-finite weights.")
        weights[start:start + len(rows)] = rows.div_(scale[:, None]).round_().clamp_(-127, 127)
        scales[start:start + len(rows)] = scale
    return weights, scales


def convert(source, output):
    source_shards = defaultdict(list)
    index = json.loads((source / "model.safetensors.index.json").read_text(encoding="utf-8"))
    for name, shard in index["weight_map"].items():
        source_shards[shard].append(name)
    if set(source_shards) != set(SOURCE_SHA256) - {"tokenizer.json"}:
        raise ValueError("The checkpoint index does not match the pinned revision.")
    for name, expected in SOURCE_SHA256.items():
        if sha256(source / name) != expected:
            raise ValueError(f"SHA-256 mismatch: {name}")
        print(f"Verified {name}", flush=True)

    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    work = Path(tempfile.mkdtemp(prefix=f".{output.name}-", dir=output.parent))
    try:
        upstream = work / "upstream"
        upstream.mkdir()
        for name in MODEL_FILES:
            shutil.copyfile(source / name, upstream / name)
        (upstream / "__init__.py").touch()
        manifest = {
            "format": FORMAT, "source": REPO, "revision": REVISION,
            "shards": [], "int8_parameters": 0, "bf16_parameters": 0,
        }
        for shard, names in sorted(source_shards.items()):
            packed = {}
            with safe_open(source / shard, framework="pt", device="cpu") as tensors:
                if set(tensors.keys()) != set(names):
                    raise ValueError(f"Index contains different tensors from {shard}")
                for name in names:
                    tensor = tensors.get_tensor(name)
                    if tensor.dtype != torch.bfloat16:
                        raise ValueError(f"Unexpected dtype: {name} {tensor.dtype}")
                    if tensor.ndim == 2 and name != "model.channel_embedding.weight":
                        packed[name], packed[f"{name}.scale"] = quantize_rows(tensor)
                        manifest["int8_parameters"] += tensor.numel()
                    else:
                        packed[name] = tensor.clone()
                        manifest["bf16_parameters"] += tensor.numel()
            target = work / shard
            save_file(packed, target)
            packed.clear()
            manifest["shards"].append({
                "file": shard, "bytes": target.stat().st_size, "sha256": sha256(target),
            })
            print(f"Wrote {shard} ({target.stat().st_size:,} bytes)", flush=True)
        for name in ("runtime.py", "requirements.txt", "stream-qwen3-int8.service"):
            shutil.copyfile(Path(__file__).with_name(name), work / name)
        shutil.copyfile(Path(__file__).with_name("README.md"), work / "DEPLOY.md")
        (work / "manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )
        work.rename(output)
    except BaseException:
        shutil.rmtree(work)
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pack the pinned Stream-Qwen3-8B in CPU INT8.")
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    convert(args.source, args.output)
