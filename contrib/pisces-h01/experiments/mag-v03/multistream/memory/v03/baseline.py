"""Verified, offline loading of the single T0-v3 adapter and original channel table."""

import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import sqlite3
import subprocess
from types import SimpleNamespace

from ... import pisces_3stream_p0 as p0
from ..frozen import BASELINE, read, verify
from ..run import digest


ROOT = Path(__file__).resolve().parents[3]
REVISION = 'c1899de289a04d12100db370d81485cdf75e47ca'
BASELINE_ID = 'eb9e4f64ce71db55ffd0f17c35413b5e69a3757552890ea9a318e4f17a751983'
ASSETS = ROOT / 'assets'


def identity():
    return BASELINE_ID


def fingerprint(record):
    return hashlib.sha256(json.dumps(record, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def assets(*, evidence=False, tokenizer_only=False):
    """Use only relative paths on a transferred package. Never fall back to HF latest."""
    lock = ASSETS / 'baseline.json'
    if lock.is_file():
        record = read(lock)
        base, t0 = ASSETS / 'base', ASSETS / 't0'
    else:
        original = read(BASELINE / 'freeze.json')
        base, t0 = Path(original['base_snapshot']), BASELINE
        record = dict(revision=base.name, base=original['base_files'],
                      t0={k: v for k, v in original['checkpoint'].items() if k != 'adapter/README.md'})
        if evidence:
            verify(base=False, evidence=True)
    if fingerprint(record) != BASELINE_ID or record['revision'] != REVISION:
        raise ValueError('Unexpected Qwen3 revision or T0-v3 checkpoint manifest.')
    for folder, files in ((base, record['base']), (t0, record['t0'])):
        for name, checksum in files.items():
            if tokenizer_only and (folder == t0 or name == 'model.safetensors'):
                continue
            if digest(folder / name) != checksum:
                raise ValueError(f'Frozen weight or tokenizer changed: {name}')
    return base, t0, record


def tokenizer():
    from transformers import AutoTokenizer

    base, _, _ = assets(tokenizer_only=True)
    return AutoTokenizer.from_pretrained(str(base), local_files_only=True)


def load(device='cuda', precision='fp32', threads=4):
    if precision not in ('auto', 'fp32', 'bf16') or device not in ('cpu', 'cuda'):
        raise ValueError('Invalid MAG dtype or device.')
    base, t0, _ = assets()
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    import torch

    torch.set_float32_matmul_precision('highest')
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    if precision == 'bf16' and (device != 'cuda' or not torch.cuda.is_bf16_supported()):
        raise RuntimeError('Requested BF16 requires a BF16-capable CUDA device.')
    args = SimpleNamespace(device=device, threads=threads, precision=precision,
                           out=t0, base_snapshot=str(base))
    _, model, tok, channel = p0.load_checkpoint(args, trainable=False, local=True)
    if len(model.peft_config) != 1 or model.active_adapters != ['default']:
        raise ValueError('Expected one active, complete T0-v3 LoRA adapter.')
    model.requires_grad_(False)
    channel.requires_grad_(False)
    return model.eval(), channel.eval(), tok


def hardware(device='cuda', require_a40=False):
    import psutil
    import torch

    info = dict(python=platform.python_version(), system=platform.system(),
                sqlite=sqlite3.sqlite_version, torch=str(torch.__version__), cuda=torch.version.cuda,
                device=device, cpus=os.cpu_count(), ram_bytes=psutil.virtual_memory().total,
                disk_free_bytes=shutil.disk_usage(ROOT).free, attention='sdpa',
                deterministic=torch.are_deterministic_algorithms_enabled(),
                cublas_workspace=os.getenv('CUBLAS_WORKSPACE_CONFIG'),
                matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
                cudnn_tf32=torch.backends.cudnn.allow_tf32, baseline_id=identity(),
                revision=REVISION, t0_update=64, formal_g1='FAIL')
    if hasattr(os, 'sched_getaffinity'):
        info['cpus'] = len(os.sched_getaffinity(0))
    if device == 'cuda':
        if not torch.cuda.is_available():
            raise RuntimeError('PyTorch cannot initialize CUDA.')
        report = subprocess.check_output(
            ['nvidia-smi', '--query-gpu=name,driver_version,memory.total,memory.free',
             '--format=csv,noheader,nounits'], text=True, timeout=15)
        # Exercise the actual driver and runtime before starting a metered experiment.
        torch.ones(1, device='cuda').add_(1).item()
        free, total = torch.cuda.mem_get_info()
        info.update(nvidia_smi=report.strip().splitlines(), gpu=torch.cuda.get_device_name(),
                    gpu_count=torch.cuda.device_count(), cuda_free_bytes=free, cuda_total_bytes=total,
                    capability=torch.cuda.get_device_capability())
    if require_a40 and (device != 'cuda' or info['gpu_count'] != 1 or 'A40' not in info['gpu'].split()
                        or info['cuda_total_bytes'] < 43 * 2**30):
        raise RuntimeError('Expected one visible A40 48 GB.')
    return info
