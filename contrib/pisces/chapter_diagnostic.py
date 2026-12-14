"""Second pass over public LibriSpeech only. No route from here to an answer worker."""
import base64
import io
import json
from hashlib import sha256
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

from chapter_memory import words


def diagnostic():
    """Diagnostic worker. Send decoded words in memory to the error examiner only."""
    from chapter_listener import Embeddings, Listener, Speech, pieces
    import socket
    import torch
    if [name for _, name in socket.if_nameindex()] != ["lo"] or Path("/workspace").exists():
        raise RuntimeError("missing isolation")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(987)
    listener = Listener(Embeddings("/semantic"))
    decode = Speech()
    tokens = []
    for block in pieces(sys.stdin.buffer):
        text = decode(block)
        tokens.extend(words(text))
        listener.push(text)
    hashes = {k: sha256(v).hexdigest() for k, v in listener.finish().items()}
    print(json.dumps(dict(tokens=tokens, hashes=hashes)))


def distance(a, b):
    previous = list(range(len(b)+1))
    for i, word in enumerate(a, 1):
        current = [i]
        for j, token in enumerate(b, 1):
            current.append(min(current[-1]+1, previous[j]+1, previous[j-1]+(word != token)))
        previous = current
    return previous[-1]


def compare(root, key, original):
    from chapter_blind import BASE, feed, worker
    expected = json.loads((BASE/"evidence/chapter-sources.json").read_bytes())["chapters"][key]
    folder = root/"chapters"/key
    cmd = worker(root, "chapter_listener", "audio")
    end = cmd.index("--")
    cmd[end:end] = ["--ro-bind", BASE/"chapter_diagnostic.py", "/worker/chapter_diagnostic.py"]
    cmd[-2] = "import sys;sys.path.insert(0,'/worker');from chapter_diagnostic import diagnostic;diagnostic()"
    wire = io.BytesIO()
    feed(SimpleNamespace(stdin=wire), folder, "audio", expected)
    run = subprocess.run(cmd, input=wire.getvalue(), stdout=subprocess.PIPE, timeout=360, check=True)
    decoded = json.loads(run.stdout)
    saved = json.loads((original/f"{key}-audio.json").read_bytes())
    hashes = {k: sha256(base64.b64decode(v, validate=True)).hexdigest() for k, v in saved["states"].items()}
    raw = (folder/"words.txt").read_bytes()
    if sha256(raw).hexdigest() != expected["reference_sha256"]:
        raise ValueError("source text changed")
    text = " ".join(line.split(maxsplit=1)[1] for line in raw.decode().splitlines())
    truth = words(text)
    errors = distance(truth, decoded["tokens"])
    return dict(key=key, frames=expected["frames"], reference_words=len(truth),
                decoded_words=len(decoded["tokens"]), edits=errors, word_error_rate=round(errors/len(truth), 6),
                hashes=decoded["hashes"], both_match=hashes == decoded["hashes"])


if __name__ == "__main__":
    from chapter_source import SPEC
    for split, folder in zip(("development", "holdout"), sys.argv[2:], strict=True):
        for key in SPEC[split]:
            print(json.dumps(compare(Path(sys.argv[1]), key, Path(folder))), flush=True)
