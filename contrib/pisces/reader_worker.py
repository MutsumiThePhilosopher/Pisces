"""A disposable, local, single-language OCR session for the synthetic workbench."""
from contextlib import closing
import json
import os
from pathlib import Path
import select
import struct
import subprocess
import sys
import time

import numpy as np

LIMIT = 290*84
HEADER = struct.Struct("!II")


def receive(fd, count, deadline):
    data = bytearray()
    while len(data) < count:
        ready, _, _ = select.select([fd], [], [], max(0, deadline-time.monotonic()))
        if not ready:
            raise TimeoutError("readout timeout")
        part = os.read(fd, count-len(data))
        if not part:
            raise EOFError("reader disconnected")
        data.extend(part)
    return data


def worker(language, idle):
    from resident_reader import Reader
    with closing(Reader(language)) as reader:
        while select.select([0], [], [], idle)[0]:
            deadline = time.monotonic()+8
            try:
                w, h = HEADER.unpack(receive(0, HEADER.size, deadline))
                if not 0 < w*h <= LIMIT:
                    raise ValueError("invalid patch")
                raw = receive(0, 3*w*h, deadline)
            except EOFError:
                break
            pixels = np.frombuffer(raw, dtype=np.uint8).reshape(h, w, 3)
            text, confidence = reader.read(pixels)
            rss = int(Path("/proc/self/statm").read_text().split()[1])*os.sysconf("SC_PAGE_SIZE")
            reply = json.dumps(dict(text=text, confidence=confidence,
                                    cpu_ns=time.process_time_ns(), rss=rss)).encode()
            sys.stdout.buffer.write(HEADER.pack(len(reply), 0)+reply)
            sys.stdout.buffer.flush()
            del pixels, raw, text, reply


class Session:
    """Single caller. End the scope on withdrawal, change of source or shutdown."""
    def __init__(self, language, idle=10):
        if language not in ("eng", "chi_sim") or type(idle) is not int or not 1 <= idle <= 120:
            raise ValueError("check language and idle timeout")
        self.language = language
        self.idle = idle
        self.process = None
        self.closed = False
        self.starts = 0
        self.worker_rss = 0
        self.last_cpu_ns = 0

    def start(self):
        self.stop()
        env = {"OMP_THREAD_LIMIT": "1", "OPENBLAS_NUM_THREADS": "1", "LANG": "C.UTF-8"}
        if "TESSDATA_PREFIX" in os.environ:
            env["TESSDATA_PREFIX"] = os.environ["TESSDATA_PREFIX"]
        self.process = subprocess.Popen([sys.executable, Path(__file__).resolve(),
                                         self.language, str(self.idle)],
                                        stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        bufsize=0, stderr=subprocess.DEVNULL, env=env)
        os.set_blocking(self.process.stdin.fileno(), False)
        self.starts += 1
        self.last_cpu_ns = 0

    def stop(self):
        process, self.process = self.process, None
        if process:
            process.stdin.close()
            try:
                process.wait(timeout=1)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            finally:
                process.stdout.close()

    def close(self):
        self.closed = True
        self.stop()

    def read(self, pixels, permit):
        if self.closed:
            raise RuntimeError("session is closed")
        if permit() is not True:
            self.close()
            return None
        if (pixels.dtype != np.uint8 or pixels.ndim != 3 or pixels.shape[2] != 3
                or not 0 < pixels.size <= 3*LIMIT):
            raise ValueError("invalid RGB crop")
        if not self.process or self.process.poll() is not None:
            self.start()
        proc = self.process
        h, w, _ = pixels.shape
        data = memoryview(HEADER.pack(w, h)+pixels.tobytes())
        deadline = time.monotonic()+8
        try:
            fd = proc.stdin.fileno()
            while data:
                _, writable, _ = select.select([], [fd], [], max(0, deadline-time.monotonic()))
                if not writable:
                    raise TimeoutError("worker busy")
                data = data[os.write(fd, data):]
            fd = proc.stdout.fileno()
            size, flags = HEADER.unpack(receive(fd, HEADER.size, deadline))
            if not 0 < size <= 65536 or flags:
                raise ValueError("invalid readout size")
            reply = json.loads(receive(fd, size, deadline))
            self.worker_rss = max(self.worker_rss, reply["rss"])
            reply["call_cpu_ns"] = reply["cpu_ns"] - self.last_cpu_ns
            self.last_cpu_ns = reply["cpu_ns"]
            if permit() is not True:
                self.close()
                return None
            return reply
        except Exception:
            self.stop()
            raise


if __name__ == "__main__":
    worker(sys.argv[1], int(sys.argv[2]))
