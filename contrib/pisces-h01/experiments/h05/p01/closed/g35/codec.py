"""Bounded numeric checkpoints, no executable deserialization or history IDs."""
from __future__ import annotations
import base64, hashlib, json, re
from typing import Mapping
import numpy as np

SCHEMA = "pisces.h05-p0.numeric-state.v2"
DEFAULT_MAX_BYTES = 2 ** 20
MAX_ARRAYS = 64
ALLOWED_DTYPES = {"<f4", "<f8", "<i8", "<i4", "|u1", "|b1"}
KEY = re.compile(r"^[a-zA-Z][a-zA-Z0-9_]{0,63}$")

def canonical(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, ensure_ascii=True, separators=(",", ":"), allow_nan=False).encode("ascii")

def digest(obj) -> str:
    return hashlib.sha256(canonical(obj)).hexdigest()

def _checked_array(x) -> np.ndarray:
    if not isinstance(x, np.ndarray):
        raise TypeError("checkpoint tensors must be NumPy arrays, not arbitrary objects")
    if x.dtype.str not in ALLOWED_DTYPES or x.ndim > 8:
        raise ValueError(f"unsupported tensor dtype/shape: {x.dtype}, {x.shape}")
    if not np.all(np.isfinite(x)):
        raise ValueError("nonfinite state")
    return np.ascontiguousarray(x)

def encode_arrays(arrays: Mapping[str, np.ndarray], max_bytes=DEFAULT_MAX_BYTES) -> dict:
    if not isinstance(arrays, Mapping) or not 0 < len(arrays) <= MAX_ARRAYS:
        raise ValueError("checkpoint needs bounded number of tensor fields")
    total = 0
    result = {}
    for key, x in sorted(arrays.items()):
        if not isinstance(key, str) or not KEY.fullmatch(key):
            raise ValueError("invalid tensor name")
        a = _checked_array(x)
        total += a.nbytes
        if total > max_bytes:
            raise ValueError("state capacity exceeded")
        result[key] = {"shape": list(a.shape), "dtype": a.dtype.str, "data": base64.b64encode(a.tobytes()).decode("ascii")}
    return {"arrays": result, "state_bytes": total}

def decode_arrays(payload: dict, max_bytes=DEFAULT_MAX_BYTES) -> dict[str, np.ndarray]:
    if not isinstance(payload, dict) or set(payload) != {"arrays", "state_bytes"}:
        raise ValueError("invalid numeric payload fields")
    fields, claim = payload["arrays"], payload["state_bytes"]
    if type(claim) is not int or not 0 < claim <= max_bytes:
        raise ValueError("bad byte count")
    if not isinstance(fields, dict) or not 0 < len(fields) <= MAX_ARRAYS:
        raise ValueError("invalid array count")
    out, total = {}, 0
    for key, field in fields.items():
        if not isinstance(key, str) or not KEY.fullmatch(key) or not isinstance(field, dict) or set(field) != {"shape", "dtype", "data"}:
            raise ValueError("invalid tensor fields")
        shape, dt, encoded = field["shape"], field["dtype"], field["data"]
        if not isinstance(shape, list) or len(shape) > 8 or any(type(d) is not int or d < 0 or d > max_bytes for d in shape) or dt not in ALLOWED_DTYPES:
            raise ValueError("invalid shape or dtype")
        n = int(np.dtype(dt).itemsize)
        for d in shape:
            n *= d
            if n > max_bytes:
                raise ValueError("tensor capacity exceeded")
        total += n
        if total > max_bytes or not isinstance(encoded, str) or len(encoded) != ((n + 2) // 3) * 4:
            raise ValueError("payload capacity mismatch")
        raw = base64.b64decode(encoded, validate=True)
        if len(raw) != n:
            raise ValueError("tensor byte count mismatch")
        a = np.frombuffer(raw, dtype=dt).reshape(shape).copy()
        if not np.all(np.isfinite(a)):
            raise ValueError("nonfinite checkpoint state")
        out[key] = a
    if total != claim:
        raise ValueError("checkpoint size mismatch")
    return out

def pack(arrays, *, model_sha256: str, profile_sha256: str, scope: str, watermark: int, tick: int, max_bytes=DEFAULT_MAX_BYTES) -> dict:
    if not re.fullmatch(r"[0-9a-f]{64}", model_sha256) or not re.fullmatch(r"[0-9a-f]{64}", profile_sha256) or not KEY.fullmatch(scope):
        raise ValueError("invalid metadata")
    if type(watermark) is not int or watermark < 0 or type(tick) is not int or tick < 0:
        raise ValueError("invalid state counters")
    payload = {"schema": SCHEMA, "model_sha256": model_sha256, "profile_sha256":profile_sha256, "scope": scope, "watermark": watermark, "tick": tick,
               "numeric": encode_arrays(arrays,max_bytes)}
    return {"payload": payload, "sha256": digest(payload)}

def unpack(snapshot: dict, *, model_sha256: str, profile_sha256: str, scope: str, max_bytes=DEFAULT_MAX_BYTES) -> tuple[dict[str,np.ndarray], int, int]:
    if not isinstance(snapshot, dict) or set(snapshot) != {"payload", "sha256"} or digest(snapshot["payload"]) != snapshot["sha256"]:
        raise ValueError("checkpoint integrity mismatch")
    p = snapshot["payload"]
    if set(p) != {"schema", "model_sha256", "profile_sha256", "scope", "watermark", "tick", "numeric"} or p["schema"] != SCHEMA:
        raise ValueError("unsupported snapshot schema")
    if p["model_sha256"] != model_sha256 or p["profile_sha256"] != profile_sha256 or p["scope"] != scope:
        raise ValueError("model or scope mismatch")
    if type(p["watermark"]) is not int or p["watermark"] < 0 or type(p["tick"]) is not int or p["tick"] < 0:
        raise ValueError("invalid counters")
    return decode_arrays(p["numeric"],max_bytes), p["watermark"], p["tick"]
