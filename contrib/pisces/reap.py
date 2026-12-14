"""Run one Linux replay and reap descendants orphaned by nested sandboxes."""

import ctypes
import os
import subprocess
import sys


def main(command):
    if not command:
        raise SystemExit("usage: reap.py COMMAND [ARG ...]")
    libc = ctypes.CDLL(None, use_errno=True)
    PR_SET_CHILD_SUBREAPER = 36
    if libc.prctl(PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0):
        err = ctypes.get_errno()
        raise OSError(err, os.strerror(err))
    child = subprocess.Popen(command)
    adopted = 0
    while True:
        try:
            pid, status = os.wait()
        except ChildProcessError:
            break
        if pid == child.pid:
            child.returncode = os.waitstatus_to_exitcode(status)
        else:
            adopted += 1
    print(f"reaped adopted descendants: {adopted}", file=sys.stderr)
    return child.returncode if child.returncode >= 0 else 128 - child.returncode


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
