"""Load one verified backbone and keep its training/evaluation lineage explicit."""

import hashlib
import os

from . import baseline, data
from .artifacts import Cutoff, load, write
from .sessions import Workers


def freeze(path):
    tok = baseline.tokenizer()
    if path.is_file():
        manifest = load(path)
    else:
        if not data.PUBLISHED_INDEX.is_file():
            baseline.assets(evidence=True)
        manifest = data.build_manifest(tok)
    data.validate_manifest(tok, manifest)
    if not path.is_file():
        write(path, manifest)
    return manifest


class Context:
    def __init__(self, args, manifest):
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        import torch
        from .neural import Engine
        self.args = args
        self.manifest = manifest
        self.batch = args.batch
        self.kind = args.kind
        self.cutoff = Cutoff(args.until, args.watch)
        self.hourly = args.hourly
        self.cutoff.check()
        model, channel, self.tok = baseline.load(args.device, args.precision)
        torch.manual_seed(args.seed)
        self.engine = Engine(model, channel, self.tok, args.device, args.kind, args.update)
        self.workers = Workers(self.tok, args.workers)
        self.identify()

    def identify(self):
        h = hashlib.sha256()
        for name, value in self.engine.memory.state_dict().items():
            h.update(name.encode())
            h.update(value.detach().cpu().contiguous().numpy().tobytes())
        self.model_id = h.hexdigest()

    def checkpoint_config(self):
        return dict(baseline_id=baseline.identity(), manifest=self.manifest["sha256"],
                    kind=self.kind, update=self.engine.memory.update_mode, seed=self.args.seed)

    def restore(self, path):
        from .train import load_memory
        saved = load_memory(self.engine, path, self.checkpoint_config())
        self.identify()
        return saved["step"]

    def identity(self):
        from .audit import precision
        return dict(**self.checkpoint_config(), model_id=self.model_id, batch=self.batch,
                    precision=precision(self.engine))

    def close(self):
        self.workers.close()
