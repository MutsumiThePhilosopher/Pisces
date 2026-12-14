"""Observation- and query-side frozen representations for anonymous speech.

Only the small local semantic encoder and a fixed 4B word sketch operate
here. No generation, chapter index or question catalog is available.
"""
import hashlib
import json
from pathlib import Path

import torch
from torch.nn import functional as F
from safetensors import safe_open

from chapter_memory import Embeddings, WIDTH, WINDOW, STEP, words


SKETCH = 224
FEATURES = WIDTH+SKETCH


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


class FrozenEar:
    def __init__(self,semantic,table,tokenizer):
        from tokenizers import Tokenizer
        self.meaning = Embeddings(str(semantic))
        self.tokenizer = Tokenizer.from_file(str(tokenizer))
        with safe_open(table,framework="pt") as f:
            setup = json.loads(f.metadata()["setup"])
            if (setup["tokenizer"]!=digest(tokenizer) or setup["width"]!=SKETCH or
                    set(f.keys())!={"codes","scale","center"}):
                raise ValueError("incompatible word representation")
            self.code = f.get_tensor("codes")
            self.scale = f.get_tensor("scale")
        if (self.code.shape!=(setup["count"],SKETCH) or self.code.dtype!=torch.int8 or
                self.scale.shape!=(len(self.code),1) or not (self.scale>0).all()):
            raise ValueError("word representation shape")
        self.manifest = dict(semantic=digest(Path(semantic)/"model.safetensors"),table=digest(table),
                             tokenizer=digest(tokenizer),revision=setup["revision"])

    @torch.no_grad()
    def encode(self,lines):
        if not 1<=len(lines)<=128 or any(not line or len(line)>1024 for line in lines):
            raise ValueError("one bounded batch only")
        # Prefixing one blank gives a consistent lexical boundary in
        # both questions and material from the middle of an utterance.
        encoded = self.tokenizer.encode_batch([" "+s for s in lines],add_special_tokens=False)
        ids = [torch.tensor(x.ids,dtype=torch.long) for x in encoded]
        if not all(0<len(x)<=256 for x in ids):
            raise ValueError("token budget")
        rows = torch.nn.utils.rnn.pad_sequence(ids,batch_first=True,padding_value=-1)
        key = rows.clamp_min(0)
        vectors = self.code[key].float()*self.scale[key]*(rows>=0).unsqueeze(2)
        lexical = F.normalize(vectors.sum(1),dim=1)
        sem = torch.from_numpy(self.meaning(lines))
        return torch.cat((sem,lexical),1)


def phrases(text):
    """Normalize only the public reference arm. Audio is handled online."""
    tokens = words(text)
    offset = 0
    while offset+WINDOW<=len(tokens):
        yield tokens[offset:offset+WINDOW]
        offset += STEP
    if len(tokens)-offset>WINDOW-STEP or (not offset and tokens):
        yield tokens[offset:]
