"""Measure matched changes using one-shot and session-scoped local OCR."""
import argparse
from contextlib import closing
from hashlib import sha256
import json
import os
from pathlib import Path
import resource
from statistics import median
import time

from notice_readout_replay import grade, words
from notice_score import observations
from resident_reader import Reader
from reader_worker import Session
from self_cpu import reaped_ns
from visual_attention import read_regions
from visual_shape import ShapedReadout


def resident_kib():
    pages = int(Path("/proc/self/statm").read_text().split()[1])
    return pages*os.sysconf("SC_PAGE_SIZE")//1024


def sample():
    return time.perf_counter_ns(), time.process_time_ns(), reaped_ns()


def measured(folder, mode):
    raw = (folder/"trace.json").read_bytes()
    trace = json.loads(raw)
    lang = "chi_sim" if trace.get("corpus") == "zh" else "eng"
    focus = ShapedReadout()
    rows, readings, resident = [], [], []
    reader = None
    before_rss = None
    digest = sha256()

    def consume(patch):
        nonlocal reader, before_rss
        if before_rss is None:
            before_rss = resident_kib()
        t0, p0, c0 = sample()
        active_cpu = 0
        if mode == "worker":
            if reader is None:
                reader = Session(lang)
            response = reader.read(patch, lambda: True)
            active_cpu = response["call_cpu_ns"]
            answer = response["text"]
        elif mode == "command":
            answer = next(read_regions([dict(pixels=patch)], language=lang))["text"]
        elif mode == "reload":
            with closing(Reader(lang)) as one:
                answer, _ = one.read(patch)
        elif mode == "session":
            if reader is None:
                reader = Reader(lang)
            answer, _ = reader.read(patch)
        else:
            raise ValueError("unrecognized reader mode")
        t1, p1, c1 = sample()
        resident.append(resident_kib())
        tokens = words(answer)
        digest.update(json.dumps(tokens, ensure_ascii=False).encode()+b"\n")
        readings.append((stamp, tokens))
        rows.append(dict(wall_us=(t1-t0)//1000, cpu_us=(p1-p0+(active_cpu if mode == "worker" else c1-c0))//1000,
                         reaped_us=(c1-c0)//1000, pixels=patch.size//3))

    try:
        for stamp, image in observations(folder, trace):
            focus.read(stamp, image, lambda: True, consume)
    finally:
        if reader:
            reader.close()
    # Compare at the call boundary. Model load is in the first call. Idle
    # residency, final worker exit and screen selection are not billed as OCR.
    if not rows:
        raise ValueError("no reads measured")
    worker_info = (dict(worker_starts=reader.starts, worker_peak_bytes=reader.worker_rss)
                   if mode == "worker" else {})
    return dict(**worker_info, trace=sha256(raw).hexdigest(), mode=mode, language=lang, reading_hash=digest.hexdigest(),
                accuracy=grade(trace, readings), input_pixels=sum(r["pixels"] for r in rows),
                first_cpu_us=rows[0]["cpu_us"], next_median_cpu_us=median(r["cpu_us"] for r in rows[1:]),
                cpu_us=sum(r["cpu_us"] for r in rows), wall_us=sum(r["wall_us"] for r in rows),
                reaped_us=sum(r["reaped_us"] for r in rows),
                rss_at_first_input_kib=before_rss, high_sampled_rss_kib=max(resident),
                rss_after_final_read_kib=resident[-1],
                highest_child_rss_kib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
                observations=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("mode", choices=("command", "reload", "session", "worker"))
    args = parser.parse_args()
    print(json.dumps(measured(args.folder, args.mode), ensure_ascii=False))
