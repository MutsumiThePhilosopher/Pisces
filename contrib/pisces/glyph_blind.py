"""Allow a local reader to see numbered crops while withholding the scoring catalog."""
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from glyph_replay import score


def sealed(source, traineddata, *, below=None):
    base = Path(__file__).resolve().parent
    with tempfile.TemporaryDirectory() as temporary:
        crops = Path(temporary)
        for original in source.glob("*.png"):
            shutil.copyfile(original, crops/original.name)
        args = ["bwrap", "--unshare-all", "--die-with-parent", "--new-session", "--clearenv",
                "--ro-bind", "/usr", "/usr", "--ro-bind", "/lib", "/lib", "--ro-bind", "/lib64", "/lib64",
                "--ro-bind", sys.prefix, sys.prefix, "--tmpfs", "/usr/share/locale",
                "--ro-bind", "/etc/fonts", "/etc/fonts", "--ro-bind", "/var/cache/fontconfig", "/var/cache/fontconfig",
                "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp", "--chdir", "/tmp",
                "--ro-bind", crops, "/pixels", "--ro-bind", traineddata, "/models/chi_sim.traineddata",
                "--setenv", "TESSDATA_PREFIX", "/models", "--setenv", "HOME", "/tmp",
                "--setenv", "OPENBLAS_NUM_THREADS", "1", "--setenv", "OMP_THREAD_LIMIT", "1",
                "--setenv", "LANG", "C.UTF-8"]
        for name in ("glyph_raster.py", "glyph_review.py", "glyph_replay.py", "resident_reader.py"):
            args.extend(["--ro-bind", base/name, "/reader/"+name])
        args += ["--", sys.executable, "-I", "-B", "-c", """
import json, sys, socket
from pathlib import Path
sys.path.insert(0, '/reader')
from glyph_replay import infer
paths = ['/workspace', '/pixels/reference.json', '/usr/share/locale/zh_CN']
scope = dict(visible=[p for p in paths if Path(p).exists()], network=[i for _, i in socket.if_nameindex()])
print(json.dumps(dict(scope=scope, **infer(Path('/pixels'), below=json.loads(sys.argv[1]))), ensure_ascii=False))
""", json.dumps(below)]
        out = subprocess.run(args, check=True, stdout=subprocess.PIPE, timeout=200)
        result = json.loads(out.stdout)
        if result["scope"] != dict(visible=[], network=["lo"]):
            raise ValueError("scope changed")
        return result


def run(source, data, destination, *, below=None):
    forecast = sealed(source, data, below=below)
    payload = json.dumps(forecast, ensure_ascii=False, sort_keys=True).encode()
    with destination.open("xb") as output:
        output.write(payload)
    labels = (source/"reference.json").read_bytes()
    summary = score(json.loads(labels), forecast)
    return dict(scope=forecast["scope"], predictions=sha256(payload).hexdigest(),
                observations=sha256(labels).hexdigest(), reader=sha256(data.read_bytes()).hexdigest(), **summary)


if __name__ == "__main__":
    from argparse import ArgumentParser
    parser = ArgumentParser(description=__doc__)
    for key in ("source", "data", "destination"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--below", type=int, choices=(90,))
    print(json.dumps(run(**vars(parser.parse_args())), indent=2))
