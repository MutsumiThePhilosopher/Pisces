"""Exchange measurements with a sequential learner. Never load the trial labels."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess

from reading_policy import Budget, outcome

BASE = Path(__file__).resolve().parent
TRAIN = ("pilot-319", "xfce-7109", "dunst-9067", "xfce-8017", "lower-8017",
         "xfce-en-31813", "dunst-zh-22943")
VALIDATION = ("dunst-en-42737", "xfce-zh-13919")
TRANSFER = tuple("-".join(map(str, spec[:3])) for spec in
                 json.loads((BASE/"recent_protocol.json").read_bytes())["evaluation"])
SEEDS = (1709, 3491, 7963)


def program(venv):
    cfg = (venv/"pyvenv.cfg").read_text().splitlines()
    base = Path(next(s.split(" = ")[1] for s in cfg if s.startswith("home = "))).parent
    cmd = ["bwrap", "--unshare-all", "--die-with-parent", "--new-session", "--clearenv",
           "--ro-bind", "/usr", "/usr", "--ro-bind", "/lib", "/lib", "--ro-bind", "/lib64", "/lib64",
           "--ro-bind", base, base, "--ro-bind", venv, "/venv",
           "--tmpfs", "/tmp", "--proc", "/proc", "--dev", "/dev", "--chdir", "/tmp",
           "--setenv", "HOME", "/tmp", "--setenv", "USER", "observer",
           "--setenv", "OPENBLAS_NUM_THREADS", "1",
           "--setenv", "MKL_NUM_THREADS", "1", "--setenv", "OMP_NUM_THREADS", "1",
           "--setenv", "LANG", "C.UTF-8", "--setenv", "PATH", "/venv/bin:/usr/bin"]
    for name in ("reading_policy.py", "reading_net.py", "reading_actor.py"):
        cmd.extend(["--ro-bind", BASE/name, "/actor/"+name])
    return cmd + ["--", "/venv/bin/python", "-I", "-B", "-c",
                  "import sys;sys.path.insert(0,'/actor');from reading_actor import main;main()"]


def send(proc, obj):
    proc.stdin.write(json.dumps(obj, separators=(",", ":"), allow_nan=False)+"\n")
    proc.stdin.flush()


def receive(proc):
    line = proc.stdout.readline()
    if not line:
        raise RuntimeError("actor closed the channel prematurely")
    return json.loads(line)


def exercise(proc, sequence):
    budget = Budget()
    predictions = []
    for row in sequence:
        # No committed answer, no feedback. No next row is sent until then.
        budget.advance(row["dt"])
        send(proc, [row["dt"], row["x"]])
        action, forecast = receive(proc)
        budget.spend(action)
        predictions.append([action, forecast])
        send(proc, outcome(row["outcomes"][action-1] if action else None).tolist())
    send(proc, None)
    return dict(predictions=predictions, **receive(proc))


def run(root, venv, dest, *, dev=False):
    tests = VALIDATION if dev else TRANSFER
    data = {n: (root/(n+".json")).read_bytes() for n in TRAIN+tests}
    digest = {name: sha256(raw).hexdigest() for name, raw in data.items()}
    train = [json.loads(data[name])["rows"] for name in TRAIN]
    sessions = [json.loads(data[name])["rows"] for name in tests]
    trials = []
    seeds = SEEDS[:1] if dev else SEEDS
    with subprocess.Popen(program(venv), stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, text=True) as actor:
        try:
            send(actor, dict(train=train, sessions=len(tests), seeds=seeds, epochs=90))
            environment = receive(actor)
            if environment["scope"] != ["lo"] or environment["visible"]:
                raise ValueError("isolation failed")
            while (header := receive(actor)) is not None:
                outputs = {name: exercise(actor, rows) for name, rows in zip(tests, sessions, strict=True)}
                trials.append(dict(**header, results=outputs))
                print(header["seed"], header["name"], flush=True)
            if actor.wait(timeout=15):
                raise RuntimeError("incomplete run")
        finally:
            if actor.poll() is None:
                actor.terminate()
    result = dict(environment=environment, sealed=True, development=dev, quick=False,
                  source=digest, tests=tests, trials=trials)
    with dest.open("x") as stream:
        json.dump(result, stream, separators=(",", ":"), allow_nan=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "venv", "dest"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--dev", action="store_true")
    run(**vars(parser.parse_args()))
