"""Bound an owned model subprocess and stop it when its ticket retires."""

import os
import signal
import subprocess
import time


class DeliberationCancelled(Exception):
    pass


def completion(argv, *, env, cwd, active, timeout=25):
    with subprocess.Popen(argv, env=env, cwd=cwd, text=True, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, start_new_session=True) as worker:
        deadline = time.monotonic() + timeout
        try:
            while True:
                if not active():
                    raise DeliberationCancelled
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise subprocess.TimeoutExpired(argv, timeout)
                try:
                    output, error = worker.communicate(timeout=min(.15, remaining))
                except subprocess.TimeoutExpired:
                    continue
                if worker.returncode:
                    raise subprocess.CalledProcessError(worker.returncode, argv, output=output, stderr=error)
                return output
        finally:
            if worker.poll() is None:
                try:
                    os.killpg(worker.pid, signal.SIGTERM)
                    worker.wait(timeout=.5)
                except ProcessLookupError:
                    pass
                except subprocess.TimeoutExpired:
                    pass
                try:
                    os.killpg(worker.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
