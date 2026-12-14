"""Test one real QMP input in disposable firmware. No operating system is attached."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from unittest.mock import patch

import windows_vm
from guest_input import GuestInput


def exercise(prefix):
    dispatch = windows_vm.command
    history = []
    report = {}
    ticks = 0
    gate = previous = None

    def intercept(stream, name, **args):
        nonlocal ticks, gate, previous
        result = dispatch(stream, name, **args)
        if name != "screendump":
            return result
        ticks += 1
        if ticks not in (14, 29):
            return result

        def capture():
            dispatch(stream, "screendump", filename="verify.ppm")
            return Path("verify.ppm").read_bytes()

        def send(key):
            history.append(key)
            dispatch(stream, "send-key", keys=[{"type": "qcode", "data": key}])

        before = capture()
        if gate is None:
            gate = GuestInput("lab", send, capture)
            gate.grant("pisces", ["ret"], 60)
            previous = gate.propose("pisces", "ret", before)
            report["first_frame"] = sha256(before).hexdigest()
            return result
        gate.attach(send, capture)
        report["replacement"] = gate.apply("pisces", previous)
        report["inherited_keys"] = gate.describe("pisces")["keys"]
        gate.grant("pisces", ["ret"], 20)
        stale = gate.propose("pisces", "ret", before)
        gate.revoke()
        report["revoked"] = gate.apply("pisces", stale)
        gate.grant("pisces", ["ret"], 20)
        stale = gate.propose("pisces", "ret", before)
        gate.attach(send, capture)
        report["reattached"] = gate.apply("pisces", stale)
        time.sleep(1)
        report["stable_before_input"] = before == capture()
        gate.grant("pisces", ["ret"], 20)
        ticket = gate.propose("pisces", "ret", before)
        report["other_actor"] = gate.apply("other", ticket)
        report["authorized"] = gate.apply("pisces", ticket)
        report["duplicate"] = gate.apply("pisces", ticket)
        time.sleep(4)
        after = capture()
        report["frame_changed"] = before != after
        report["hashes"] = [sha256(frame).hexdigest() for frame in (before, after)]
        report["dispatches"] = history
        return result

    with TemporaryDirectory() as root, patch.object(windows_vm, "command", intercept):
        windows_vm.run(prefix, Path(root)/"guest-a", None, 15)
        windows_vm.run(prefix, Path(root)/"guest-b", None, 15)
    print(json.dumps(report), flush=True)
    assert report["first_frame"] == report["hashes"][0], "different guest frames confound replacement"
    assert report["replacement"] == "not_pending" and report["inherited_keys"] == []
    assert report["stable_before_input"] and report["frame_changed"]
    assert history == ["ret"] and report["authorized"] == "acknowledged"
    assert all(report[k] == "not_pending" for k in ("revoked", "reattached", "other_actor", "duplicate"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prefix", type=Path, default=Path("/usr"))
    exercise(parser.parse_args().prefix.resolve())
