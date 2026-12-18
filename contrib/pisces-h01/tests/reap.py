"""Supply wait(2) for orphaned children on Linux guests where PID 1 is tail.

The command and its tests are untouched. No fixtures or statuses are filtered.
"""
import ctypes
import os
import subprocess
import sys
import time


def main(args):
    if sys.platform != "linux":
        return subprocess.call(args)
    if ctypes.CDLL(None, use_errno=True).prctl(36, 1, 0, 0, 0):  # PR_SET_CHILD_SUBREAPER
        raise OSError(ctypes.get_errno(), "cannot act as subreaper")
    p = subprocess.Popen(args)
    n = 0
    while p.returncode is None:
        pid, status = os.wait()
        if pid == p.pid:
            p.returncode = os.waitstatus_to_exitcode(status)
        else:
            n += 1
    deadline = time.monotonic() + 6
    while time.monotonic() < deadline:
        try:
            pid, _ = os.waitpid(-1, os.WNOHANG)
        except ChildProcessError:
            break
        if not pid:
            time.sleep(0.05)
        else:
            n += 1
    else:
        print("warning: test descendants still present", file=sys.stderr)
    print(f"Reaped {n} adopted children", file=sys.stderr)
    return p.returncode if p.returncode >= 0 else 128 - p.returncode


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
