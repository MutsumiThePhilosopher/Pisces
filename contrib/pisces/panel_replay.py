"""The examiner cannot transmit another observation until the current decision is committed."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

BASE = Path(__file__).resolve().parent


def command(tessdata):
    cmd = ["bwrap", "--unshare-all", "--die-with-parent", "--new-session", "--clearenv",
           "--ro-bind", "/usr", "/usr", "--ro-bind", "/lib", "/lib", "--ro-bind", "/lib64", "/lib64",
           "--ro-bind", sys.prefix, sys.prefix, "--tmpfs", "/usr/share/sounds",
           "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp", "--chdir", "/tmp",
           "--setenv", "OPENBLAS_NUM_THREADS", "1", "--setenv", "OMP_THREAD_LIMIT", "1",
           "--setenv", "HOME", "/tmp", "--setenv", "LANG", "C.UTF-8", "--setenv", "USER", "listener"]
    if tessdata:
        cmd.extend(["--ro-bind", tessdata, "/models", "--setenv", "TESSDATA_PREFIX", "/models"])
    for name in ("sound_stream", "sound_memory", "recurrent_audio", "acoustic_signature", "acoustic_pair",
                 "audible_focus", "resident_reader", "contrast_strip", "panel_listener"):
        cmd.extend(["--ro-bind", BASE/(name+".py"), "/worker/"+name+".py"])
    return cmd+["--", sys.executable, "-I", "-B", "-c",
                "import sys;sys.path.insert(0,'/worker');from panel_listener import main;main()"]


def run(folder, tessdata=None):
    original = (folder/"trace.json").read_bytes()
    inputs = json.loads(original)
    pcm = (folder/"output.pcm").read_bytes()
    if sha256(pcm).hexdigest() != inputs["audio"]["sha256"]:
        raise ValueError("mismatched audio")
    language = "chi_sim" if inputs["examiner"]["language"] == "zh" else "eng"
    proc = subprocess.Popen(command(tessdata if language == "chi_sim" else None),
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    def header(info):
        proc.stdin.write((json.dumps(info)+"\n").encode())
    result = []
    passed = 0
    try:
        header([inputs["shape"], language])
        for i,(stamp,digest) in enumerate(inputs["frames"]):
            image = (folder/f"{i:04}.z").read_bytes()
            if sha256(image).hexdigest() != digest or not passed <= stamp*32 <= len(pcm):
                raise ValueError("frame or order changed")
            audio = pcm[passed:stamp*32]
            passed += len(audio)
            header([stamp, len(audio), len(image)])
            proc.stdin.write(audio)
            proc.stdin.write(image)
            proc.stdin.flush()
            line = proc.stdout.readline()
            if not line:
                raise RuntimeError("listener stopped")
            result.extend(json.loads(line))
        proc.stdin.close()
        if proc.wait(timeout=20):
            raise RuntimeError("listener did not close")
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        proc.stdin.close()
        proc.stdout.close()
    return dict(source=sha256(original).hexdigest(), duration_ms=passed//32, decisions=result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--tessdata", type=Path)
    print(json.dumps(run(**vars(parser.parse_args())), ensure_ascii=False, indent=2))
