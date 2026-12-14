"""Referee-side pipe for LibriSpeech. Never mount the corpus or question files in a worker."""
import base64
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

from chapter_memory import BYTES, unpack
from chapter_source import SPEC

BASE = Path(__file__).resolve().parent


def worker(root, module, mode):
    if module not in ("chapter_listener", "chapter_answer"):
        raise ValueError("unknown worker")
    venv = root/"venv"
    cfg = (venv/"pyvenv.cfg").read_text().splitlines()
    base = Path(next(s.split(" = ")[1] for s in cfg if s.startswith("home = "))).parent
    cmd = ["bwrap", "--unshare-all", "--die-with-parent", "--new-session", "--clearenv",
           "--ro-bind", "/usr", "/usr", "--ro-bind", "/lib", "/lib", "--ro-bind", "/lib64", "/lib64",
           "--ro-bind", base, base, "--ro-bind", venv, "/venv",
           "--tmpfs", "/tmp", "--proc", "/proc", "--dev", "/dev", "--chdir", "/tmp",
           "--ro-bind", root/"semantic", "/semantic"]
    env = dict(USER="listener", HOME="/tmp", PATH="/venv/bin:/usr/bin", LANG="C.UTF-8",
               OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1",
               HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    for key, val in env.items():
        cmd.extend(["--setenv", key, val])
    if mode == "audio" and module == "chapter_listener":
        cmd.extend(["--ro-bind", root/"whisper", "/speech"])
    for name in ("chapter_memory.py", module+".py"):
        cmd.extend(["--ro-bind", BASE/name, "/worker/"+name])
    return cmd + ["--", "/venv/bin/python", "-I", "-B", "-c",
                  f"import sys;sys.path.insert(0,'/worker');from {module} import main;main(sys.argv[1])", mode]


def feed(proc, folder, mode, expected):
    if mode == "reference":
        raw = (folder/"words.txt").read_bytes()
        if sha256(raw).hexdigest() != expected["reference_sha256"]:
            raise ValueError("reference changed")
        # Send fixed-size word groups, without utterance boundaries.
        tokens = [token.lower() for row in raw.decode().splitlines() for token in row.split()[1:]]
        for i in range(0, len(tokens), 29):
            proc.stdin.write((" ".join(tokens[i:i+29])+"\n").encode())
        return
    import soundfile as sf
    digest = sha256()
    for i in range(expected["clips"]):
        path = folder/f"{i:04}.flac"
        digest.update(path.read_bytes())
        for samples in sf.blocks(path, blocksize=16000, dtype="int16"):
            proc.stdin.write(samples.astype("<i2", copy=False).tobytes())
    if digest.hexdigest() != expected["parts_sha256"]:
        raise ValueError("recording changed")


def listen(root, key, mode):
    if key not in SPEC["development"]+SPEC["holdout"] or mode not in ("audio", "reference"):
        raise ValueError("unregistered session")
    expected = json.loads((BASE/"evidence/chapter-sources.json").read_bytes())["chapters"][key]
    cmd = worker(root, "chapter_listener", mode)
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        try:
            feed(proc, root/"chapters"/key, mode, expected)
            proc.stdin.close()
            proc.stdin = None
            raw, _ = proc.communicate(timeout=300)
            if proc.returncode:
                raise RuntimeError("listener failed")
        finally:
            if proc.poll() is None:
                proc.kill()
    response = json.loads(raw)
    if mode == "audio" and response["frames"] != expected["frames"]:
        raise ValueError("incomplete recording")
    for name, value in response["states"].items():
        data = base64.b64decode(value, validate=True)
        unpack(data)
        if len(data) != BYTES or name not in ("adaptive", "recent"):
            raise ValueError("wrong budget")
    return response


def capture(root, split, out):
    out.mkdir(mode=0o700)
    for key in SPEC[split]:
        for mode in ("reference", "audio"):
            record = listen(root, key, mode)
            with (out/f"{key}-{mode}.json").open("x") as dest:
                json.dump(record, dest, separators=(",", ":"))
            print(key, mode, record["frames"], record["words"], record["windows"], record["encode_ms"], flush=True)


if __name__ == "__main__":
    capture(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]))
