"""Byte-bounded shadow framing: stable prefix, local focus, atomic broadcast."""
from dataclasses import dataclass
from hashlib import sha256

from shadow import encode


@dataclass(frozen=True)
class Frame:
    wire: bytes
    prefix: bytes
    prefix_hash: str
    groups: tuple[str, ...]


def pack(layers, *, byte_cap):
    """Keep high-priority layers first; attempt each broadcast group whole.

    Prefix equality is byte-level evidence for a cache-friendly arrangement,
    not a measurement of a provider's cache hit or tokenization.
    """
    if type(byte_cap) is not int or byte_cap < 0:
        raise ValueError("invalid frame capacity")

    def line(name, value):
        return encode([name, value]) + b"\n"

    out = bytearray()

    def append(row):
        if len(out) + len(row) > byte_cap:
            return False
        out.extend(row)
        return True

    for row in layers["workset"]:
        if not append(line("workset", row)):
            break
    prefix = bytes(out)
    for row in layers["focus"]:
        if not append(line("focus", row)):
            break
    groups = []
    for group in layers["broadcast"]:
        if group["parent"] and group["parent"] not in groups:
            continue
        if append(line("broadcast", group)):
            groups.append(group["id"])
    return Frame(bytes(out), prefix, sha256(prefix).hexdigest(), tuple(groups))
