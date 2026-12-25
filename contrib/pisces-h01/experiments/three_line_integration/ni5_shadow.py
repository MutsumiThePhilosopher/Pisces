"""Opt-in NI-5 advisory read for the isolated three-line experiment."""
import asyncio
import json
import os
from pathlib import Path
import re
import signal
import sys
from tempfile import TemporaryDirectory
import time

from pisces_h01 import predict
from pisces_h01.codec import Rejected

REQUEST = "pisces.ni5.dialogue.request.v1"
RESPONSE = "pisces.ni5.dialogue.response.v1"
SCOPE = "ni5_public_dialogue_v1"
LABELS = ("request", "confirm", "offer", "inform", "notify", "close")
BATCH = 16
BUDGET_SECONDS = 2.2
MAX_RESPONSE_BYTES = 16 * 1024
SCORER = Path(__file__).resolve().parents[4] / "nc/ni/dialogue_shadow.py"
ECHO = dict(id="prediction_id", corpus="corpus", source_commit="source_commit", seed="seed",
            view="view", state_revision="state_revision", valid_until_ms="expires_at_ms")
CONTROL_FIELDS = {"schema", "enabled", "scope", *ECHO.values()}
FALLBACKS = frozenset({
    "artifact_integrity", "artifact_unavailable", "deadline", "disabled", "expired",
    "input_too_large", "invalid_file", "invalid_json", "invalid_query", "invalid_request",
    "outside_scope", "profile_mismatch", "source_mismatch", "stale_state", "unknown_state",
    "worker_failed",
})


def baseline(reason):
    return dict(schema=RESPONSE, status="use_baseline", reason=reason, prediction=None)


def control_failure(request):
    if (type(request) is not dict or request.keys() != CONTROL_FIELDS
            or request["schema"] != REQUEST or type(request["enabled"]) is not bool):
        return "invalid_request"
    if not request["enabled"]:
        return "disabled"
    if request["scope"] != SCOPE:
        return "outside_scope"
    if (
        any(type(request[key]) is not str or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", request[key])
            for key in ("prediction_id", "corpus", "source_commit", "view"))
        or type(request["seed"]) is not int or not -(2**63) <= request["seed"] < 2**63
        or type(request["state_revision"]) is not str
        or not re.fullmatch(r"[0-9a-f]{64}", request["state_revision"])
        or type(request["expires_at_ms"]) is not int or not 0 <= request["expires_at_ms"] < 2**53
    ):
        return "invalid_request"
    if request["expires_at_ms"] * 1_000_000 <= time.time_ns():
        return "expired"
    return None


def validated_response(response, request):
    if (type(response) is not dict or response.keys() != {"schema", "status", "reason", "prediction"}
            or response["schema"] != RESPONSE):
        return baseline("worker_failed")
    if response["status"] == "use_baseline":
        reason = response["reason"]
        if type(reason) is str and reason in FALLBACKS and response["prediction"] is None:
            return baseline(reason)
    if response["status"] != "scored" or response["reason"] is not None:
        return baseline("worker_failed")
    prediction = response["prediction"]
    if (
        type(prediction) is not dict or prediction.keys() != {*ECHO, "label_order", "probabilities"}
        or any(type(prediction[key]) is not type(request[source]) or prediction[key] != request[source]
               for key, source in ECHO.items())
        or prediction["label_order"] != list(LABELS)
    ):
        return baseline("worker_failed")
    rows = prediction["probabilities"]
    if (
        type(rows) is not list or len(rows) != BATCH
        or any(type(row) is not list or len(row) != len(LABELS)
               or any(type(p) not in (int, float) or not 0 <= p <= 1 for p in row) for row in rows)
    ):
        return baseline("worker_failed")
    return response


def unique_object(pairs):
    result = dict(pairs)
    if len(pairs) != len(result):
        raise ValueError("duplicate field")
    return result


async def read_shadow(request, public_query_path, *, enabled=False):
    """Score an explicitly scoped public numeric batch without host-state access."""
    if enabled is not True:
        return baseline("disabled")
    failure = control_failure(request)
    if failure:
        return baseline(failure)
    request = request.copy()
    remaining = (request["expires_at_ms"] * 1_000_000 - time.time_ns()) / 1e9
    process = None
    finished = False
    try:
        async with asyncio.timeout(min(BUDGET_SECONDS, remaining)):
            with TemporaryDirectory(prefix="pisces-ni5-control.") as tmp:
                control = Path(tmp, "request.json")
                control.write_text(json.dumps(request, separators=(",", ":")), encoding="utf-8")
                process = await asyncio.create_subprocess_exec(
                    sys.executable, "-E", "-s", "-B", str(SCORER), str(control),
                    os.path.abspath(public_query_path),
                    stdin=asyncio.subprocess.DEVNULL, stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.DEVNULL, start_new_session=True,
                    env={"PATH": os.defpath, "LANG": "C.UTF-8", "OPENBLAS_NUM_THREADS": "1",
                         "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"},
                )
                try:
                    await process.stdout.readexactly(MAX_RESPONSE_BYTES + 1)
                except asyncio.IncompleteReadError as exc:
                    raw = exc.partial
                else:
                    return baseline("worker_failed")
                if await process.wait() != 0:
                    return baseline("worker_failed")
                response = json.loads(raw, object_pairs_hook=unique_object)
                if time.time_ns() >= request["expires_at_ms"] * 1_000_000:
                    return baseline("deadline")
                finished = True
                return validated_response(response, request)
    except TimeoutError:
        return baseline("deadline")
    except (OSError, TypeError, ValueError, RecursionError):
        return baseline("worker_failed")
    finally:
        if process is not None and not finished:
            # A scorer can exit while its worker still holds the output pipe.
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            await process.communicate()


def forecast_draft(response, request, *, row, label, target, horizon_ms):
    """Return one bound binary forecast draft for an explicitly authorized caller."""
    if control_failure(request) or validated_response(response, request)["status"] != "scored":
        return None
    if type(row) is not int or not 0 <= row < BATCH or label not in LABELS:
        return None
    probability = response["prediction"]["probabilities"][row][LABELS.index(label)]
    draft = dict(target=target, horizon_ms=horizon_ms, outcomes=["yes", "no"],
                 probabilities=[probability, 1 - probability])
    try:
        predict.validate("register", draft)
    except Rejected:
        return None
    return draft
