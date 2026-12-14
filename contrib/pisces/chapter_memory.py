"""Bounded feature-only impression. No access to a question, a transcript index or a clip ID."""
import re

import numpy as np

WIDTH = 384
CAPACITY = 80
WINDOW = 24
STEP = 12
BYTES = 1 + CAPACITY*(WIDTH//8)
WORD = re.compile(r"[a-z]+(?:'[a-z]+)?|[0-9]+")


def words(text):
    return WORD.findall(text.casefold())


def unit(x):
    return x/np.linalg.norm(x, axis=-1, keepdims=True).clip(1e-7)


class Embeddings:
    def __init__(self, folder):
        import torch
        from transformers import AutoTokenizer, AutoModel
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True, trust_remote_code=False)
        self.model = AutoModel.from_pretrained(folder, local_files_only=True, use_safetensors=True,
                                               trust_remote_code=False).eval()
        if self.model.config.hidden_size != WIDTH:
            raise ValueError("wrong model width")

    def __call__(self, texts):
        with self.torch.inference_mode():
            batch = self.tokenizer(texts, padding=True, truncation=True, max_length=128, return_tensors="pt")
            emb = self.model(**batch).last_hidden_state
            mask = batch["attention_mask"].unsqueeze(-1)
            out = (emb*mask).sum(1)/mask.sum(1)
            return unit(out.numpy())


def unpack(state):
    if len(state) != BYTES or state[0] > CAPACITY:
        raise ValueError("invalid state")
    count = state[0]
    width = WIDTH//8
    payload = np.frombuffer(state[1:], np.uint8).reshape(CAPACITY, width)
    if payload[count:].any():
        raise ValueError("nonempty padding")
    values = np.unpackbits(payload[:count], axis=-1).astype(np.float32)
    return unit(2*values-1)


class Memory:
    """Compress online. When full, remove the most redundant older neighbor."""
    def __init__(self, recent=False):
        self.recent = recent
        self.rows = []
        self.changes = 0

    def add(self, vector):
        if vector.shape != (WIDTH,) or not np.isfinite(vector).all():
            raise ValueError("wrong embedding")
        self.rows.append(np.packbits(vector > 0))
        if len(self.rows) > CAPACITY:
            if self.recent:
                index = 0
            else:
                rows = np.asarray(self.rows)
                overlap = np.bitwise_xor(rows[:-1], rows[1:])
                distance = np.unpackbits(overlap, axis=-1).sum(-1)
                index = int(distance.argmin())
            del self.rows[index]
            self.changes += 1

    def export(self):
        data = bytes([len(self.rows)])+b"".join(row.tobytes() for row in self.rows)
        return data.ljust(BYTES, b"\0")


class Listener:
    def __init__(self, encode):
        self.encode = encode
        self.buffer = []
        self.seen = self.count = 0
        self.memories = {"adaptive": Memory(), "recent": Memory(recent=True)}

    def push(self, text):
        tokens = words(text)
        self.seen += len(tokens)
        self.buffer.extend(tokens)
        while len(self.buffer) >= WINDOW:
            self.commit(self.buffer[:WINDOW])
            del self.buffer[:STEP]

    def commit(self, tokens):
        vector, = self.encode([" ".join(tokens)])
        for bank in self.memories.values():
            bank.add(vector)
        self.count += 1

    def finish(self):
        if self.buffer and (not self.count or len(self.buffer) > WINDOW-STEP):
            self.commit(self.buffer)
        self.buffer.clear()
        return {k: v.export() for k, v in self.memories.items()}
