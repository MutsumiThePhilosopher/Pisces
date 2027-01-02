"""Isolated A02 preflight for the reused local RWKV-7 backend."""

from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

from .evidence import _json, _manifest
from .rwkv_reference import RWKVBackend, _file_sha256
from .storage import encode


FORMAT = "pisces-a02/rwkv-probe-1"
FRAMES = ("\nObservation: A was updated.", "\nObservation: A was checked.")
TAIL = "\nNext:"
CANDIDATES = (" WAIT", " OBSERVE A", " OBSERVE B")
HISTORIES = {"update_then_check": (0, 1), "check_then_update": (1, 0)}


def _array_hash(array):
    descriptor = encode([array.dtype.str, list(array.shape)]).encode("ascii")
    return sha256(descriptor + b"\0" + array.tobytes(order="C")).hexdigest()


def _save_state(np, backend, state, destination):
    arrays = backend.snapshot(state)
    part = destination.with_suffix(".part")
    with part.open("xb") as stream:
        np.savez(stream, *arrays)
        stream.flush()
        os.fsync(stream.fileno())
    part.replace(destination)
    return {"sha256": _file_sha256(destination), "arrays": len(arrays),
            "state_bytes": sum(array.nbytes for array in arrays),
            "state_digest": backend.state_digest(state)}


def _read_state(np, backend, path, record):
    if _file_sha256(path) != record["sha256"]:
        raise ValueError("checkpoint SHA-256 mismatch")
    with np.load(path, allow_pickle=False) as checkpoint:
        names = [f"arr_{index}" for index in range(record["arrays"])]
        if sorted(checkpoint.files) != sorted(names):
            raise ValueError("checkpoint arrays do not match its manifest")
        result = backend.restore([checkpoint[name] for name in names])
    if backend.state_digest(result) != record["state_digest"]:
        raise ValueError("restored recurrent state digest mismatch")
    return result


def _score_candidates(np, backend, state, logits, menu):
    snapshot = backend.snapshot(state)
    scores = {}
    for candidate in menu:
        tokens = backend.encode(candidate)
        if not tokens:
            raise ValueError("empty candidate encoding")
        logits_at_token = logits
        branch = backend.restore(snapshot)
        terms = []
        for index, token in enumerate(tokens):
            values = logits_at_token.astype(np.float64)
            terms.append(float(values[token] - np.logaddexp.reduce(values)))
            if index + 1 < len(tokens):
                logits_at_token, branch = backend.step(token, branch)
        scores[candidate] = sum(terms) / len(terms)
    return scores


def _readout(np, backend, token, state):
    # Reuse the S01 shadow probe's identity-head technique in an isolated process.
    # Compare with the unmodified forward from the same state.
    snapshot = backend.snapshot(state)
    native, next_state = backend.step(token, state)
    state_digest = backend.state_digest(next_state)
    torch = backend._torch
    weights = backend._model.z
    head = weights["head.weight"]
    identity = torch.eye(head.shape[0], dtype=head.dtype, device=head.device)
    backend._model.z = {**weights, "head.weight": identity}
    try:
        hidden, shadow = backend.step(token, backend.restore(snapshot))
    finally:
        backend._model.z = weights
    vector = torch.from_numpy(hidden).to(device=head.device, dtype=head.dtype)
    projected = (vector @ head).detach().cpu().numpy()
    if not all(np.isfinite(values).all() for values in (native, hidden, projected)):
        raise ValueError("non-finite RWKV readout")
    return native, next_state, {
        "hidden_dimensions": int(hidden.size),
        "hidden_digest": _array_hash(hidden),
        "native_logits_digest": _array_hash(native),
        "next_state_digest": state_digest,
        "projection_exact": bool(np.array_equal(native, projected)),
        "projection_max_abs_error": float(np.max(np.abs(native.astype(np.float32) - projected.astype(np.float32)))),
        "readout_preserves_state": backend.state_digest(shadow) == state_digest,
    }


def _measure(np, backend, state, tail, *, reverse_menu=False):
    for token in tail[:-1]:
        _, state = backend.step(token, state)
    logits, state, result = _readout(np, backend, tail[-1], state)
    before = backend.state_digest(state)
    menu = CANDIDATES[::-1] if reverse_menu else CANDIDATES
    scores = _score_candidates(np, backend, state, logits, menu)
    if not all(np.isfinite(list(scores.values()))):
        raise ValueError("non-finite candidate score")
    result["candidate_scores"] = scores
    result["score_preserves_state"] = backend.state_digest(state) == before
    return result


def _worker(stage, weights, device, threads, output):
    import numpy as np

    load_start = perf_counter()
    backend = RWKVBackend(weights, threads, device=device)
    load_seconds = perf_counter() - load_start
    frames = [backend.encode(text) for text in FRAMES]
    tail = backend.encode(TAIL)
    if not tail or any(not tokens for tokens in frames):
        raise ValueError("empty public frame encoding")
    fingerprint = {**backend.fingerprint, "numpy": np.__version__,
                   "reference_sha256": _file_sha256(Path(__file__).with_name("rwkv_reference.py"))}
    result = {}
    if stage == "capture":
        checkpoints = {}
        state_digest = {}
        for label, order in HISTORIES.items():
            state = backend.init_state()
            for index in order:
                for token in frames[index]:
                    _, state = backend.step(token, state)
            checkpoints[label] = _save_state(np, backend, state, output / f"{label}.npz")
            state_digest[label] = checkpoints[label]["state_digest"]
            result[label] = _measure(np, backend, state, tail)
        payload = {"format": FORMAT, "fingerprint": fingerprint, "checkpoints": checkpoints,
                   "public_frame_tokens": frames, "common_tail_tokens": tail,
                   "prefix_states_distinct": len(set(state_digest.values())) == len(HISTORIES)}
    else:
        previous = json.loads((output / "capture.json").read_text(encoding="utf-8"))
        if previous["format"] != FORMAT or previous["fingerprint"] != fingerprint:
            raise ValueError("RWKV checkpoint fingerprint differs from this process")
        swapped = dict(zip(HISTORIES, reversed(HISTORIES), strict=True))
        for receiving_label, origin in swapped.items():
            state = _read_state(np, backend, output / f"{origin}.npz", previous["checkpoints"][origin])
            result[receiving_label] = _measure(np, backend, state, tail, reverse_menu=True)
        payload = {"format": FORMAT, "fingerprint": fingerprint, "swapped_from": swapped}
    payload.update({"process_id": os.getpid(), "load_seconds": load_seconds, "measurements": result})
    if device == "cuda":
        payload["peak_cuda_allocated_bytes"] = backend._torch.cuda.max_memory_allocated()
    _json(output / f"{stage}.json", payload)


def _stage(stage, weights, device, threads, output):
    with (output / f"{stage}.log").open("wb") as log:
        try:
            proc = subprocess.run([sys.executable, "-m", "pisces.model_probe", stage, str(weights),
                                   device, str(threads), str(output)], stdout=log, stderr=subprocess.STDOUT,
                                  check=False, timeout=180)
        except subprocess.TimeoutExpired:
            return f"{stage} timed out"
    return f"{stage} exited {proc.returncode}" if proc.returncode else None


def run_probe(output, weights, device, threads):
    output = output.resolve()
    weights = weights.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=False)
    manifest = _manifest()
    manifest.update(scope="RWKV isolated synthetic backend preflight", device=device, formal_acceptance=False)
    tests = {}
    error = _stage("capture", weights, device, threads, output)
    if error is None:
        first = json.loads((output / "capture.json").read_text(encoding="utf-8"))
        manifest["model_hash"] = first["fingerprint"]["weights"]
        manifest["vocab_hash"] = first["fingerprint"]["vocab"]["sha256"]
        tests["load_and_save"] = True
        tests["different_prefix_states"] = first["prefix_states_distinct"]
        tests["same_tail_distinguishes_states"] = len({
            arm["native_logits_digest"] for arm in first["measurements"].values()
        }) == len(HISTORIES)
        tests["last_hidden_projection"] = all(
            arm["projection_exact"] and arm["readout_preserves_state"] for arm in first["measurements"].values()
        )
        error = _stage("restart", weights, device, threads, output)
        if error is None:
            second = json.loads((output / "restart.json").read_text(encoding="utf-8"))
            tests["two_processes"] = first["process_id"] != second["process_id"]
            tests["swapped_state_replays_exactly"] = all(
                measurement == first["measurements"][second["swapped_from"][label]]
                for label, measurement in second["measurements"].items()
            )
            tests["all_legal_candidates_scored_without_mutation"] = all(
                set(arm["candidate_scores"]) == set(CANDIDATES) and arm["score_preserves_state"]
                for arm in (*first["measurements"].values(), *second["measurements"].values())
            )
    report = {"passed": error is None and all(tests.values()), "weights": str(weights), "device": device,
              "checks": tests, "error": error, "model_hash": manifest["model_hash"], "formal_acceptance": False,
              "candidate_scoring": "mean token log likelihood, shadow only"}
    _json(output / "manifest.json", manifest)
    _json(output / "summary.json", report)
    return report


if __name__ == "__main__":
    stage, weights, device, threads, output = sys.argv[1:]
    _worker(stage, Path(weights), device, int(threads), Path(output))
