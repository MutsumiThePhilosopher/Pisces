"""Offer a bounded, read-only NI-5 prediction to an offline synthetic caller."""
import argparse
from dataclasses import dataclass
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import time
from typing import Callable

import numpy as np

from association import CLASSES, FRAME, QUERIES, STATE_BYTES, WIDTH, load_core
from closure import ClosedAdapter, ClosedChannel, HARNESS, ROOT
from verify import check_trace

REQUEST_SCHEMA = "pisces.ni5.shadow.request.v1"
RESPONSE_SCHEMA = "pisces.ni5.shadow.response.v1"
RELEASE_PATH = ROOT / "NI5-SHADOW-RELEASE.json"
RELEASE_SHA256 = "977cff82a6393686e6d86d00588cce3828c0fc9d7fe392fd05aa3e97b49f9faf"
SCOPE = "ni5_synthetic_source_v1"
REGISTRY_VERSION = "pisces.ni5.shadow.release.v1"
MAX_CONTROL_BYTES = 4096
MAX_QUERY_BYTES = 48 * 1024
MAX_SNAPSHOT_BYTES = 128 * 1024
BUDGET_NS = 2_200_000_000
TOKEN = re.compile(r"[A-Za-z0-9_-]{1,64}")
REVISION = re.compile(r"[0-9a-f]{64}")
FIELDS = {"schema", "enabled", "scope", "prediction_id", "family", "projection", "state_id",
          "state_revision", "expires_at_ms"}


class Rejected(ValueError):
    """A host-boundary decision with a stable, caller-facing reason."""


@dataclass(frozen=True)
class Attempt:
    response: dict
    audit: dict | None
    elapsed_ns: int


def require(condition, reason):
    if not condition:
        raise Rejected(reason)


def unique_object(pairs):
    obj = dict(pairs)
    require(len(obj) == len(pairs), "invalid_json")
    return obj


def reject_constant(_literal):
    raise Rejected("invalid_json")


def parse_json(raw):
    return json.loads(raw, object_pairs_hook=unique_object, parse_constant=reject_constant)


def read_bounded(path, limit):
    fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_CLOEXEC)
    with os.fdopen(fd, "rb") as source:
        require(stat.S_ISREG(os.fstat(source.fileno()).st_mode), "invalid_file")
        data = source.read(limit + 1)
        require(len(data) <= limit, "input_too_large")
        return data


def verified_bytes(path, limit, expected):
    try:
        raw = read_bounded(path, limit)
    except (OSError, Rejected) as exc:
        raise Rejected("artifact_unavailable") from exc
    require(hashlib.sha256(raw).hexdigest() == expected, "artifact_integrity")
    return raw


def fallback(reason, start=None):
    elapsed = 0 if start is None else time.monotonic_ns() - start
    return Attempt(dict(schema=RESPONSE_SCHEMA, status="use_baseline", reason=reason, prediction=None),
                   audit=None, elapsed_ns=elapsed)


def token(value):
    return isinstance(value, str) and TOKEN.fullmatch(value) is not None


def validate_control(request, start):
    require(isinstance(request, dict) and set(request) == FIELDS and request["schema"] == REQUEST_SCHEMA
            and type(request["enabled"]) is bool, "invalid_request")
    require(request["enabled"], "disabled")
    require(request["scope"] == SCOPE, "outside_scope")
    require(all(token(request[key]) for key in ("prediction_id", "family", "state_id"))
            and type(request["projection"]) is int and type(request["expires_at_ms"]) is int
            and 0 <= request["expires_at_ms"] < 2**53
            and isinstance(request["state_revision"], str) and REVISION.fullmatch(request["state_revision"]),
            "invalid_request")
    wall = time.time_ns()
    expires = request["expires_at_ms"] * 1_000_000
    require(wall < expires, "expired")
    return min(start + BUDGET_NS, time.monotonic_ns() + expires - wall)


def time_left(deadline):
    remaining = deadline - time.monotonic_ns()
    require(remaining > 0, "deadline")
    return remaining / 1_000_000_000


class DeadlineChannel(ClosedChannel):
    """Cap worker stage waits by the same monotonic acceptance deadline."""

    def __init__(self, deadline, **boot):
        self.deadline = deadline
        boot["timeout"] = time_left(deadline)
        super().__init__(**boot)

    def _receive(self):
        self.timeout = time_left(self.deadline)
        answer = super()._receive()
        time_left(self.deadline)
        return answer


def read_query(make_query):
    try:
        batch = make_query()
    except (OSError, ValueError, TypeError, RecursionError) as exc:
        raise Rejected("invalid_query") from exc
    require(isinstance(batch, list) and len(batch) == QUERIES, "invalid_query")
    for row in batch:
        require(isinstance(row, list) and len(row) == WIDTH
                and all(type(entry) in (int, float) and -1 <= entry <= 1 for entry in row)
                and all(entry == 0 for entry in row[120:]), "invalid_query")
    vector = np.asarray(batch, dtype=np.float32)
    require(np.all(np.linalg.norm(vector, axis=1) <= 1.001), "invalid_query")
    return vector.ravel()


def load_registered(request):
    manifest = parse_json(verified_bytes(RELEASE_PATH, 8192, RELEASE_SHA256))
    require(manifest["schema"] == REGISTRY_VERSION and manifest["scope"] == SCOPE, "artifact_integrity")
    state = manifest["states"].get(request["state_id"])
    require(state is not None, "unknown_state")
    require(request["family"] == state["family"] and request["projection"] == manifest["projection"], "profile_mismatch")
    require(request["state_revision"] == state["revision"], "stale_state")
    for path, expected in manifest["harness_sha256"].items():
        verified_bytes(HARNESS / path, 128 * 1024, expected)
    core = ROOT / "association.py"
    verified_bytes(core, 64 * 1024, manifest["core_sha256"])
    registry = ROOT / "results/ni1-source"
    source = parse_json(verified_bytes(registry / "run-lock.json", 8192, manifest["source_run_lock_sha256"]))
    profile = manifest["profiles"][state["family"]]
    require(source["model_sha256"][profile["model"]] == profile["model_sha256"], "artifact_integrity")
    model_path = registry / profile["model"]
    model = load_core(BytesIO(verified_bytes(model_path, 32 * 1024, profile["model_sha256"])))
    adapter = ClosedAdapter(core, model_path, model, width=FRAME, classes=QUERIES*CLASSES, state_bytes=STATE_BYTES)
    require(adapter.boot["core_sha256"] == manifest["core_sha256"]
            and adapter.metadata["model_sha256"] == profile["model_sha256"], "artifact_integrity")
    snapshot = parse_json(verified_bytes(registry / state["file"], MAX_SNAPSHOT_BYTES, state["file_sha256"]))
    require(snapshot["sha256"] == state["revision"] and snapshot["payload"]["tick"] == 0, "artifact_integrity")
    return adapter, snapshot


def predict(request, make_query: Callable[[], list]) -> Attempt:
    """Accept a synthetic prediction request; the caller retains all decisions."""
    start = time.monotonic_ns()
    try:
        deadline = validate_control(request, start)
        adapter, snapshot = load_registered(request)
        time_left(deadline)
        with_worker = DeadlineChannel(deadline, **adapter.boot)
        try:
            policy = with_worker.sealed["policy"]
            require(policy["policy"] == "linux-libseccomp-deny-default" and policy["tsync"]
                    and policy["fds"] == [0, 1, 2] and not policy["open_files_after_seal"]
                    and not policy["network_after_seal"], "worker_failed")

            def reveal():
                time_left(deadline)
                query = read_query(make_query)
                require(time.time_ns() < request["expires_at_ms"]*1_000_000, "deadline")
                time_left(deadline)
                return query

            logits, audit = adapter.score(with_worker, snapshot, reveal)
            check_trace(audit, STATE_BYTES)
        finally:
            with_worker.close()
        require(time.time_ns() < request["expires_at_ms"]*1_000_000, "deadline")
        time_left(deadline)
        z = np.asarray(logits, dtype=np.float64).reshape(QUERIES, CLASSES)
        require(np.isfinite(z).all(), "worker_failed")
        p = np.exp(z-z.max(axis=1,keepdims=True))
        prediction = dict(id=request["prediction_id"], scope=SCOPE, state_revision=request["state_revision"],
                          family=request["family"], projection=request["projection"], coverage="synthetic_source_fixture",
                          valid_until_ms=request["expires_at_ms"], outcome_order=list(range(CLASSES)),
                          probabilities=(p/p.sum(axis=1,keepdims=True)).tolist())
        result = dict(schema=RESPONSE_SCHEMA, status="scored", reason=None, prediction=prediction)
        finished = time.monotonic_ns()
        require(finished < deadline and time.time_ns() < request["expires_at_ms"]*1_000_000, "deadline")
        return Attempt(result, audit, finished-start)
    except Rejected as exc:
        return fallback(str(exc),start)
    except (TimeoutError, subprocess.TimeoutExpired):
        return fallback("deadline",start)
    except (OSError, ValueError, RuntimeError, AssertionError, KeyError, TypeError, RecursionError):
        return fallback("worker_failed",start)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", type=Path, help="path to caller metadata (JSON; at most 4 KiB)")
    parser.add_argument("query", type=Path, help="path to the 8 x 128 numeric JSON array")
    args = parser.parse_args()
    try:
        request = parse_json(read_bounded(args.request, MAX_CONTROL_BYTES))
    except (OSError, ValueError, RecursionError):
        attempt = fallback("invalid_request")
    else:
        attempt = predict(request, lambda:parse_json(read_bounded(args.query, MAX_QUERY_BYTES)))
    print(json.dumps(attempt.response, allow_nan=False, separators=(",", ":")))


if __name__ == "__main__":
    main()
