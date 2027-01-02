"""Single-token recurrent inference and portable CPU state snapshots."""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
from importlib.metadata import version
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterable, Protocol, Sequence

if TYPE_CHECKING:
    import numpy as np


class RandomSource(Protocol):
    def random(self) -> float: ...


class Backend(Protocol):
    name: str
    fingerprint: dict[str, Any]

    def encode(self, text: str) -> list[int]: ...

    def decode(self, tokens: Sequence[int]) -> str: ...

    def token_bytes(self, token: int) -> bytes: ...

    def init_state(self) -> None: ...

    def step(self, token: int, state: Any) -> tuple[np.ndarray, Any]: ...

    def snapshot(self, state: Any) -> list[np.ndarray]: ...

    def restore(self, snapshot: Sequence[np.ndarray]) -> Any: ...

    def state_digest(self, state: Any) -> str: ...


def _array_digest(arrays: Iterable[np.ndarray]) -> str:
    digest = hashlib.sha256(b"pisces-state-v1\0")
    for array in arrays:
        descriptor = json.dumps([array.dtype.str, array.shape]).encode("ascii")
        digest.update(len(descriptor).to_bytes(4, "big"))
        digest.update(descriptor)
        digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


def _check_layout(
    arrays: Sequence[np.ndarray],
    shapes: Sequence[tuple[int, ...]],
    dtypes: Sequence[np.dtype],
) -> None:
    if len(arrays) != len(shapes) or any(
        array.shape != shape or array.dtype != dtype
        for array, shape, dtype in zip(arrays, shapes, dtypes, strict=True)
    ):
        raise ValueError("Checkpoint state arrays do not match the backend layout or dtype")


def sample(
    logits: Sequence[float] | np.ndarray,
    rng: RandomSource,
    temperature: float = 0.7,
    top_k: int = 30,
) -> int:
    """Sample over the highest logits using the runtime's checkpointable RNG."""
    import numpy as np

    values = np.asarray(logits, dtype=np.float64)
    if values.ndim != 1 or not values.size or not np.isfinite(values).all():
        raise ValueError("Expected a nonempty vector of finite logits")
    if not math.isfinite(temperature) or temperature < 0 or top_k < 1:
        raise ValueError("Expected a finite nonnegative temperature and positive top_k")
    if temperature == 0 or top_k == 1:
        return int(values.argmax())

    # Stable ordering resolves tied logits by token ID, including at the top-k boundary.
    candidates = np.argsort(-values, kind="stable")[:top_k]
    peak = float(values[candidates[0]])
    weights = [math.exp((float(values[token]) - peak) / temperature) for token in candidates]
    remaining = float(rng.random()) * sum(weights)
    for token, weight in zip(candidates, weights):
        remaining -= weight
        if remaining < 0:
            return int(token)
    return int(candidates[-1])


class ToyBackend:
    """Deterministic UTF-8 byte model for testing state continuity and event order."""

    name = "toy"

    def __init__(self) -> None:
        self.fingerprint = {
            "backend": self.name,
            "weights": None,
            "vocab": "utf-8-bytes",
            "layout": [[2]],
            "dtype": "uint64",
            "version": 1,
        }

    def encode(self, text: str) -> list[int]:
        return list(text.encode("utf-8"))

    def decode(self, tokens: Sequence[int]) -> str:
        return bytes(tokens).decode("utf-8", errors="replace")

    def token_bytes(self, token: int) -> bytes:
        return bytes([token])

    def init_state(self) -> None:
        return None

    def step(self, token: int, state: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
        import numpy as np

        history, count = (0, 0) if state is None else map(int, state)
        history = ((history ^ (1 + int(token))) * 1099511628211) & ((1 << 64) - 1)
        state = np.array([history, count + 1], dtype="<u8")
        rng = random.Random(history)
        logits = np.full(256, -12.0, dtype=np.float32)
        logits[32:127] = [rng.random() * 8 - 4 for _ in range(95)]
        return logits, state

    def snapshot(self, state: np.ndarray | None) -> list[np.ndarray]:
        return [] if state is None else [state.copy()]

    def restore(self, snapshot: Sequence[np.ndarray]) -> np.ndarray | None:
        import numpy as np

        if not snapshot:
            return None
        _check_layout(snapshot, [(2,)], [np.dtype("<u8")])
        return snapshot[0].copy()

    def state_digest(self, state: np.ndarray | None) -> str:
        return _array_digest(() if state is None else (state,))


def _file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class RWKVBackend:
    """RWKV-7 single-token reference forward on CPU or CUDA."""

    name = "rwkv"
    end_of_text_token = 0
    vocab_name = "rwkv_vocab_v20230424"

    def __init__(self, weights: Path, threads: int = 4, *, device: str = "cpu") -> None:
        import numpy as np

        weights = Path(weights).expanduser().resolve()
        if weights.suffix != ".pth" or not weights.is_file():
            raise FileNotFoundError(f"RWKV weights file missing or missing .pth suffix: {weights}")
        if threads < 1:
            raise ValueError("RWKV CPU threads must be positive")
        if device not in {"cpu", "cuda"}:
            raise ValueError("RWKV device must be cpu or cuda")

        os.environ["RWKV_V7_ON"] = "1"
        # Torch dispatches the reference tensor operations to CUDA. The optional
        # RWKV JIT CUDA extension is unnecessary for the one-token forward.
        os.environ["RWKV_CUDA_ON"] = "0"
        import torch
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but this PyTorch environment cannot access a CUDA device")
        from rwkv import utils as rwkv_utils
        from rwkv.model import RWKV

        torch.set_num_threads(threads)
        self._torch = torch
        self._device = torch.device("cuda", torch.cuda.current_device()) if device == "cuda" else torch.device("cpu")
        shift_dtype = torch.float16 if device == "cuda" else torch.float32
        strategy = f"{self._device} {'fp16' if device == 'cuda' else 'fp32'}"
        self.weights_path = weights
        self._model = RWKV(model=weights.with_suffix("").as_posix(), strategy=strategy)
        self._pipeline = rwkv_utils.PIPELINE(self._model, self.vocab_name)
        self._token_table = self._pipeline.tokenizer.idx2token
        vocab_file = Path(rwkv_utils.__file__).with_name(f"{self.vocab_name}.txt")

        # Each layer stores attention shift, recurrent matrix, and channel-mix shift.
        channels = self._model.args.n_embd
        heads = self._model.n_head
        head_size = self._model.head_size
        layer_shapes = [(channels,), (heads, head_size, head_size), (channels,)]
        layers = self._model.args.n_layer
        self._shapes = layer_shapes * layers
        self._torch_dtypes = [shift_dtype, torch.float32, shift_dtype] * layers
        np_shift_dtype = np.dtype("float16" if device == "cuda" else "float32")
        self._dtypes = [np_shift_dtype, np.dtype("float32"), np_shift_dtype] * layers
        self.fingerprint = {
            "backend": self.name,
            "weights": _file_sha256(weights),
            "vocab": {"name": self.vocab_name, "sha256": _file_sha256(vocab_file)},
            "layout": [list(shape) for shape in self._shapes],
            "dtype": "float32",
            "version": {"rwkv": version("rwkv"), "torch": str(torch.__version__)},
        }
        if device == "cuda":
            self.fingerprint.update(
                device=str(self._device),
                strategy=strategy,
                dtype=[dtype.name for dtype in self._dtypes],
                torchscript_optimization=False,
                cuda=torch.version.cuda,
                gpu=torch.cuda.get_device_name(self._device),
                capability=list(torch.cuda.get_device_capability(self._device)),
            )

    def encode(self, text: str) -> list[int]:
        return self._pipeline.encode(text)

    def decode(self, tokens: Sequence[int]) -> str:
        return self._pipeline.decode([token for token in tokens if token in self._token_table])

    def token_bytes(self, token: int) -> bytes:
        # RWKV also accepts reserved IDs that have no text bytes, including EOS 0.
        return self._token_table.get(token, b"")

    def init_state(self) -> None:
        return None

    def step(self, token: int, state: Any) -> tuple[np.ndarray, Any]:
        if state is None:
            # The upstream zero-state helper uses module globals from the most
            # recently constructed model. Allocate against this instance.
            state = [
                self._torch.zeros(shape, dtype=dtype, device=self._device)
                for shape, dtype in zip(self._shapes, self._torch_dtypes, strict=True)
            ]
        if self._device.type == "cuda":
            # The optimized GraphExecutor can switch FP16 execution paths
            # after warm-up, which changes the recurrent replay.
            with self._torch.jit.optimized_execution(False):
                logits, state = self._model.forward([int(token)], state)
        else:
            logits, state = self._model.forward([int(token)], state)
        return logits.detach().cpu().numpy(), state

    def snapshot(self, state: Any) -> list[np.ndarray]:
        if state is None:
            return []
        return [tensor.detach().cpu().numpy().copy(order="C") for tensor in state]

    def restore(self, snapshot: Sequence[np.ndarray]) -> Any:
        if not snapshot:
            return None
        _check_layout(snapshot, self._shapes, self._dtypes)
        return [self._torch.from_numpy(array.copy(order="C")).to(self._device) for array in snapshot]

    def state_digest(self, state: Any) -> str:
        return _array_digest(() if state is None else (tensor.detach().cpu().numpy() for tensor in state))
