"""Grade adaptive probes through a single-bit interactive boundary."""

from itertools import combinations
import json
from pathlib import Path
import random
import subprocess

from blind_plan_replay import EXAMPLES, changed, execute_source, expected, read_line, source_for
from impression_replay import OPS, TEST, TRAIN, grade

EDITS = [ops for n in (1, 2) for ops in combinations(OPS, n)]


def training(probes):
    rows = []
    for state in TRAIN:
        before = execute_source(source_for(state))
        for ops in EDITS:
            after = execute_source(source_for(changed(state, ops)))
            rows.append([ops, [int(before(p) != after(p)) for p in probes]])
    return rows


def replay(probes, budget=4, fixed=False, flip=False, verify=False):
    reader = Path(__file__).with_name("active_reader.py").resolve()
    args = ["bwrap", "--unshare-all", "--die-with-parent", "--new-session", "--clearenv",
            "--ro-bind", "/usr", "/usr", "--ro-bind", "/lib", "/lib", "--ro-bind", "/lib64", "/lib64",
            "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp", "--ro-bind", reader, "/reader.py",
            "--chdir", "/tmp", "--", "/usr/bin/python3", "-I", "-B", "/reader.py"]
    rows = []
    with subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, bufsize=0) as process:
        def send(value):
            process.stdin.write((json.dumps(value)+"\n").encode())
        try:
            if read_line(process) != [False, ["lo"]]:
                raise RuntimeError("missing process isolation")
            examples = training(probes)
            send(examples)
            signatures = list(zip(*(bits for _, bits in examples)))
            for state in TEST:
                before = execute_source(source_for(state))
                for ops in EDITS:
                    target = changed(state, ops)
                    path = []
                    send([budget, fixed, verify])
                    while True:
                        answer = read_line(process)
                        if "probe" not in answer:
                            break
                        i = answer["probe"]
                        if (type(i) is not int or not 0 <= i < len(probes)
                                or sum(q[0] == i for q in path) >= 1 + int(verify is True) or len(path) >= budget):
                            raise ValueError("invalid observation request")
                        probe = probes[i]
                        bit = int(before(probe) != expected(target, probe))
                        corrupt = not path or (flip == "persistent" and i == path[0][0])
                        if type(flip) is int:
                            corrupt = len(path)+1 == flip
                        if flip == "correlated" and path:
                            corrupt = signatures[i] == signatures[path[0][0]]
                        shown = 1-bit if flip and corrupt else bit
                        path.append([i, shown])
                        send(shown)
                    passed = grade(state, ops, answer, 120000+len(rows), 2)
                    rows.append(dict(path=path, truth=list(ops), proposed=answer["ops"],
                                     remaining=answer["remaining"], passed=passed))
            process.stdin.close()
            if process.wait(timeout=5):
                raise RuntimeError("reader failed")
        finally:
            if process.poll() is None:
                process.kill()
    return rows


def study():
    result = {}
    for seed in range(48, 56):
        probes = random.Random(seed).sample(EXAMPLES, len(EXAMPLES))
        for name, budget, fixed, flip in (("adaptive",4,False,False), ("fixed",4,True,False),
                                         ("input_order",4,"input",False),
                                         ("short",3,False,False), ("corrupted",4,False,True),
                                         ("verified",8,False,False), ("transient",8,False,True),
                                         ("persistent",8,False,"persistent")):
            rows = replay(probes, budget, fixed, flip, verify=budget == 8)
            record = result.setdefault(name, dict(passed=0, declined=0, wrong=0, questions=0, examples={}))
            for case, row in enumerate(rows):
                outcome = "passed" if row["passed"] else "wrong" if row["proposed"] else "declined"
                record[outcome] += 1
                record["questions"] += len(row["path"])
                record["examples"].setdefault(outcome, dict(seed=seed, case=case, **row))
    return result


if __name__ == "__main__":
    print(json.dumps(study(), indent=2, sort_keys=True))
