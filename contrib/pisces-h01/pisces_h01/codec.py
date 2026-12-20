"""Strict, small JSON values at all untrusted boundaries. Never interpolate in SQL or Bash."""
from __future__ import annotations

import hashlib
import json
import math
import re
import time
import uuid
from datetime import datetime, timezone


class Rejected(ValueError):
    """Fixed diagnostic codes only. Do not include an untrusted string in errors."""


class Fault(RuntimeError):
    """I/O, integrity and operator configuration failures. Fail closed."""


def require(ok, code="invalid"):
    if not ok:
        raise Rejected(code)


def canonical(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def hashed(obj):
    return hashlib.sha256(canonical(obj).encode()).hexdigest()


def key(*parts):
    return str(uuid.uuid5(uuid.NAMESPACE_URL, "pisces.h01/" + canonical(parts)))


def uid(value):
    require(isinstance(value, str) and re.fullmatch(
        "[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}", value), "uuid")
    return value


def millis():
    return time.time_ns() // 1_000_000


def native_time(ts):
    try:
        dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
        require(dt.tzinfo is not None, "native_time")
        return int(dt.astimezone(timezone.utc).timestamp() * 1000)
    except (TypeError, ValueError, AttributeError, OSError, OverflowError):
        raise Rejected("native_time") from None


def number(value, lo=0, hi=2**53-1, integer=False):
    require(type(value) is int or (not integer and type(value) is float
                                    and math.isfinite(value)), "number")
    require(lo <= value <= hi, "range")
    return value


def timestamp(value):
    return number(value, integer=True)


def flag(value):
    require(type(value) is bool, "boolean")
    return value


def name(value, n=96):
    require(isinstance(value, str) and 1 <= len(value) <= n
            and re.fullmatch(r"[a-zA-Z0-9][a-zA-Z_0-9.:-]*", value), "name")
    return value


def text(value, n=512, empty=False):
    require(isinstance(value, str) and (empty or value) and len(value) <= n
            and all(c.isprintable() for c in value), "text")
    return value


def one(value, choices, code="enum"):
    require(isinstance(value, str) and value in choices, code)
    return value


def array(value, n=32, minimum=0):
    require(isinstance(value, list) and minimum <= len(value) <= n, "array")
    return value


def unique_ids(value, n=32, minimum=0):
    ids = [uid(x) for x in array(value, n, minimum)]
    require(len(ids) == len(set(ids)), "duplicate_id")
    return ids


def fields(obj, required=(), optional=()):
    require(type(obj) is dict, "object")
    require(set(required) <= obj.keys(), "missing_field")
    require(not obj.keys() - set(required) - set(optional), "unexpected_field")
    return obj


def _pairs(pairs):
    result = {}
    for k, v in pairs:
        require(k not in result, "duplicate_key")
        result[k] = v
    return result


def _check_json(v, depth):
    require(depth <= 18, "json_depth")
    if type(v) is dict:
        for k, child in v.items():
            _check_json(k, depth + 1)
            _check_json(child, depth + 1)
    elif type(v) is list:
        for child in v:
            _check_json(child, depth + 1)
    elif type(v) in (float, int):
        number(v, -(2**53-1))
    elif type(v) is str:
        require("\x00" not in v and not re.search("[\ud800-\udfff]", v), "encoding")
    else:
        require(v is None or type(v) is bool, "json_type")


def parse(raw, limit=16384):
    require(type(raw) in (bytes, str) and len(raw) <= limit, "json_size")
    try:
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8")
        require(len(raw.encode()) <= limit, "json_size")
        result = json.loads(raw, object_pairs_hook=_pairs)
        _check_json(result, 0)
        return result
    except Rejected:
        raise
    except (ValueError, RecursionError, UnicodeError, OverflowError):
        raise Rejected("invalid_json") from None


# In addition to upstream traj's own pre-append credential filter. Reject
# secrets before signing: silently modifying e.g. a signed path would be unsafe.
_PRIVATE = re.compile(
    r"(?i)(?:\b(?:bearer|basic)\s+\S{8,}|"
    r"(?:[?&#]|%3f|%26)(?:key|token|access[_-]?token|refresh[_-]?token|auth|"
    r"api[_-]?key|signature|x-amz-signature|password|client_secret)(?:=|%3d)[^&\s]+|"
    r"\b(?:token|passphrase|refresh[_-]?token|id[_-]?token|session[_-]?id|client_secret)"
    r"""\s*["']?\s*[=:]\s*["']?[a-z0-9._~+/-]{12,}|(?:password|access[_-]?token|api[_-]?key|secret)"""
    r'\s*["\x27]?\s*[:=]\s*["\x27]?\S{5,}|-----BEGIN [\w ]*PRIVATE KEY|'
    r"gh[pousr]_[\w-]{15,}|github_pat_|(?:sk-|xox[a-z]-|hf_|glpat-|npm_|whsec_|"
    r"dckr_pat-|[sr]k_live_|SG\.|key-|AIza)[\w.=-]{10,}|(?:AKIA|ASIA)[A-Z0-9]{16}|"
    r"eyJ[\w-]{10,}\.[\w-]{10,}\.[\w-]{10,}|://[^/ @:]+:[^/ @]+@|<redacted:|"
    r"SK[0-9a-f]{32}|aws_secret_access_key\s*[=:]|^\d{15,16}$)"
)


def ordinary_words(text):
    """Mask only common technical *terms* for label detectors, never their values.

    Always screen the intact text first. Use the original text for display
    and delivery. E.g. 'token budget' is a measure, not a credential field.
    """
    text=re.sub(r"(?i)(?<![a-z0-9_./-])token(?=[ \t]*(?:数量|用量|上限|下限|预算|"
                r"计数|长度|消耗|限额|限制|数目|分词|数为|数是|[ \t]+(?:budget|usage|"
                r"limit|count|length|window|cost|allocation)\b)(?![ \t]*[=:：]))","词元",text)
    return re.sub(r"密码学(?=[\u3400-\u9fff，、。！？\s]|$)","加密理论",text)


def public_data(value):
    if isinstance(value, dict):
        for k, v in value.items():
            require(k.lower().replace("-", "_") not in
                    ("auth", "password", "token", "authorization", "secret", "credential",
                     "api_key", "access_token", "refresh_token", "id_token", "client_secret",
                     "passphrase", "cookie", "set_cookie"), "sensitive")
            public_data(k)
            public_data(v)
    elif isinstance(value, list):
        for v in value:
            public_data(v)
    elif isinstance(value, str):
        require(not _PRIVATE.search(value), "sensitive")
    return value
