"""Bounded, opt-in acoustic references for a different desktop."""

from hashlib import sha256

import numpy as np

from sound_memory import SoundMemory, unit

MAGIC = b"PS16K-A1"
WIDTH = 7 * 64
LIMIT = 32
MAX_BYTES = len(MAGIC) + LIMIT * WIDTH * 2


def pack(memory, indices):
    """Export only explicitly selected recurrent prototypes in caller order."""
    indices = tuple(indices)
    if not 1 <= len(indices) <= LIMIT or any(type(i) is not int or not 0 <= i < len(memory.centers)
                                            or memory.counts[i] < 3 for i in indices):
        raise ValueError("select 1..32 recurrent sounds")
    if len(indices) != len(set(indices)):
        raise ValueError("duplicate selection")
    vectors = np.stack([memory.centers[i] for i in indices])
    if (vectors.shape != (len(indices), WIDTH) or not np.isfinite(vectors).all()
            or np.any(vectors < 0) or not np.allclose(np.linalg.norm(vectors, axis=1), 1)):
        raise ValueError("invalid acoustic center")
    return MAGIC + np.rint(vectors * 65535).astype("<u2").tobytes()


def unpack(data, expected):
    """Caller pins the digest independently. No deserialization of Python objects."""
    size = len(data) - len(MAGIC)
    if (not 0 < len(data) <= MAX_BYTES or not data.startswith(MAGIC) or not size
            or size % (WIDTH * 2) or sha256(data).hexdigest() != expected):
        raise ValueError("invalid or unapproved acoustic references")
    vectors = np.frombuffer(data, dtype="<u2", offset=len(MAGIC)).reshape(-1, WIDTH) / 65535.
    if not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=.0002):
        raise ValueError("invalid acoustic norm")
    memory = SoundMemory(.94)
    memory.centers = [unit(row) for row in vectors]
    memory.counts = [0] * len(vectors)
    return memory
