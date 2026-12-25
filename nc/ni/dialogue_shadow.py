"""Score an approved public-dialogue snapshot through the offline NI-5 boundary."""
import argparse
from io import BytesIO
import json
from pathlib import Path
import subprocess
import time
from typing import Callable

import numpy as np

from closure import ClosedAdapter, HARNESS, ROOT
from sgd_dialogue_core import ARMS, DIMS, LABELS, STAGES, STATE_BYTES, load_core
from shadow_predictor import (Attempt, DeadlineChannel, MAX_CONTROL_BYTES, MAX_SNAPSHOT_BYTES, REVISION,
                              Rejected, parse_json, read_bounded, require, time_left, token, verified_bytes)
from verify import check_trace

REQUEST = "pisces.ni5.dialogue.request.v1"
RESPONSE = "pisces.ni5.dialogue.response.v1"
RELEASE = "pisces.ni5.dialogue.release.v1"
SCOPE = "ni5_public_dialogue_v1"
RELEASE_PATH = ROOT / "NI5-DIALOGUE-RELEASE.json"
RELEASE_SHA256 = "20e814b924233ad01ac061196651cd1bbbe2d2cb956192619667c706e9f86eaa"
BATCH = 16
LABEL_ORDER = ("request", "confirm", "offer", "inform", "notify", "close")
BUDGET_NS = 2_200_000_000
MAX_QUERY_BYTES = 256 * 1024
CONTROL_FIELDS = {"schema", "enabled", "scope", "prediction_id", "corpus", "source_commit", "seed", "view",
                  "state_revision", "expires_at_ms"}


def fallback(reason, start=None):
    elapsed = 0 if start is None else time.monotonic_ns() - start
    response = dict(schema=RESPONSE, status="use_baseline", reason=reason, prediction=None)
    return Attempt(response, None, elapsed)


def control(request, start):
    require(isinstance(request, dict) and set(request) == CONTROL_FIELDS and request["schema"] == REQUEST
            and type(request["enabled"]) is bool, "invalid_request")
    require(request["enabled"], "disabled")
    require(request["scope"] == SCOPE, "outside_scope")
    require(all(token(request[key]) for key in ("corpus", "view", "prediction_id", "source_commit"))
            and type(request["seed"]) is int and type(request["expires_at_ms"]) is int
            and 0 <= request["expires_at_ms"] < 2**53
            and isinstance(request["state_revision"], str) and REVISION.fullmatch(request["state_revision"]),
            "invalid_request")
    wall = time.time_ns()
    remaining = request["expires_at_ms"] * 1_000_000 - wall
    require(remaining > 0, "expired")
    return min(start + BUDGET_NS, time.monotonic_ns() + remaining)


def load_registered(request):
    release = parse_json(verified_bytes(RELEASE_PATH, 16 * 1024, RELEASE_SHA256))
    require(release["schema"] == RELEASE and release["scope"] == SCOPE, "artifact_integrity")
    origin = release["origins"].get(request["corpus"])
    require(origin is not None, "outside_scope")
    require(origin["source_commit"] == request["source_commit"], "source_mismatch")
    profile = origin["profiles"].get(str(request["seed"]))
    require(profile is not None, "profile_mismatch")
    state = profile["states"].get(request["view"])
    require(state is not None, "unknown_state")
    require(state["revision"] == request["state_revision"], "stale_state")
    directory = ROOT / "results" / origin["directory"]
    run_lock = parse_json(verified_bytes(directory / "run-lock.json", 64 * 1024, origin["source_run_lock_sha256"]))
    require(run_lock["source_commit"] == origin["source_commit"]
            and run_lock["model_sha256"][profile["model"]] == profile["model_sha256"]
            and run_lock["code_sha256"]["sgd_dialogue_core.py"] == release["core_sha256"], "artifact_integrity")
    for name, checksum in release["harness_sha256"].items():
        verified_bytes(HARNESS / name, 128 * 1024, checksum)
    core_path = ROOT / "sgd_dialogue_core.py"
    model_path = directory / profile["model"]
    verified_bytes(core_path, 64 * 1024, release["core_sha256"])
    core = load_core(BytesIO(verified_bytes(model_path, 32 * 1024, profile["model_sha256"])))
    adapter = ClosedAdapter(core_path, model_path, core, width=BATCH * DIMS,
                            classes=len(ARMS) * BATCH * LABELS, state_bytes=STATE_BYTES)
    require(core.batch == BATCH and adapter.boot["core_sha256"] == release["core_sha256"]
            and adapter.metadata["model_sha256"] == profile["model_sha256"], "artifact_integrity")
    snapshot = parse_json(verified_bytes(directory / state["file"], MAX_SNAPSHOT_BYTES, state["file_sha256"]))
    require(snapshot["sha256"] == state["revision"] and snapshot["payload"]["tick"] == 0, "artifact_integrity")
    return adapter, snapshot


def query_vector(provide_query):
    try:
        query = provide_query()
    except TimeoutError:
        raise
    except (OSError, ValueError, TypeError, RecursionError) as exc:
        raise Rejected("invalid_query") from exc
    require(isinstance(query, list) and len(query) == BATCH, "invalid_query")
    for row in query:
        require(isinstance(row, list) and len(row) == DIMS
                and all(type(value) in (int, float) and 0 <= value <= 2.001 for value in row), "invalid_query")
    vector = np.asarray(query, dtype=np.float32)
    stage = vector[:, :STAGES]
    require(np.all((stage == 0) | (stage == 1)) and np.all(stage.sum(axis=1) == 1)
            and np.all(np.linalg.norm(vector[:, STAGES:], axis=1) <= 2.001), "invalid_query")
    return vector.ravel()


def predict(request, provide_query: Callable[[], list]) -> Attempt:
    """Return exact archived-model estimates or an advisory fallback."""
    start = time.monotonic_ns()
    try:
        deadline = control(request, start)
        adapter, snapshot = load_registered(request)
        worker = DeadlineChannel(deadline, **adapter.boot)
        try:
            safety = worker.sealed["policy"]
            require(safety["policy"] == "linux-libseccomp-deny-default" and safety["tsync"]
                    and safety["fds"] == [0, 1, 2] and not safety["open_files_after_seal"]
                    and not safety["network_after_seal"], "worker_failed")

            def reveal():
                time_left(deadline)
                vector = query_vector(provide_query)
                time_left(deadline)
                return vector

            values, audit = adapter.score(worker, snapshot, reveal)
            check_trace(audit, STATE_BYTES)
        finally:
            worker.close()
        time_left(deadline)
        values = np.asarray(values).reshape(len(ARMS), BATCH, LABELS)
        delta = values[ARMS.index("delta")]
        require(np.isfinite(delta).all() and np.all((0 <= delta) & (delta <= 1)), "worker_failed")
        prediction = dict(id=request["prediction_id"], corpus=request["corpus"], source_commit=request["source_commit"],
                          seed=request["seed"], view=request["view"], state_revision=request["state_revision"],
                          valid_until_ms=request["expires_at_ms"], label_order=list(LABEL_ORDER),
                          probabilities=delta.tolist())
        finished = time.monotonic_ns()
        require(finished < deadline and time.time_ns() < request["expires_at_ms"] * 1_000_000, "deadline")
        answer = dict(schema=RESPONSE, status="scored", reason=None, prediction=prediction)
        return Attempt(answer, audit, finished - start)
    except Rejected as exc:
        return fallback(str(exc), start)
    except (TimeoutError, subprocess.TimeoutExpired):
        return fallback("deadline", start)
    except (OSError, ValueError, RuntimeError, AssertionError, KeyError, TypeError, RecursionError):
        return fallback("worker_failed", start)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control", type=Path)
    parser.add_argument("query", type=Path)
    args = parser.parse_args()
    try:
        request = parse_json(read_bounded(args.control, MAX_CONTROL_BYTES))
    except (OSError, ValueError, RecursionError):
        attempt = fallback("invalid_request")
    else:
        attempt = predict(request, lambda: parse_json(read_bounded(args.query, MAX_QUERY_BYTES)))
    print(json.dumps(attempt.response, separators=(",", ":"), allow_nan=False))


if __name__ == "__main__":
    main()
