"""Read one transient view to answer a slow visual query on anonymous pixel tiles."""
import json
import numpy as np

from frame_click import FrameClick
from visual_curiosity import VisualCuriosity
from visual_latch import VisualLatch


def history(familiar):
    reader = VisualCuriosity()
    frame = np.zeros((12, 36, 3), dtype=np.uint8)
    for tick in range(-160, 120):
        frame.fill(0)
        if (tick // 2) % 2:
            for tile in (0, 1):
                if tick >= 0 or tile == familiar:
                    frame[:, tile*12:tile*12+12] = 255
        query, _ = reader.observe(frame.copy())
        if tick >= 0 and query:
            return tick, query
    raise RuntimeError("no query")


def window(seed, active, query, focus, distractor=2):
    rng = np.random.default_rng(seed)
    base = (36, 12, bytes(36*12*3))
    def flash(tile, size):
        frame = np.zeros((12, 36, 3), dtype=np.uint8)
        y, x = rng.integers(0, 13-size, size=2)
        frame[y:y+size, 12*tile+x:12*tile+x+size] = 255
        return 36, 12, frame.tobytes()

    changes = [flash(active, 5), flash(distractor, 10)]
    rng.shuffle(changes)
    sent = []
    gate = FrameClick(lambda: base, lambda x,y: sent.append((x,y)))
    latch = VisualLatch(gate)
    latch.feed(base)
    latch.read()
    grant = gate.grant("reader", base, (0, 0, 36, 12), 5)
    ticket = gate.propose("reader", grant, 1, 1)
    if focus is not None:
        latch.focus_next(focus["bounds"])
    for image in [*changes, base]:
        latch.feed(image)
    sample = latch.read()
    assert gate.apply("reader", ticket) == "not_pending" and not sent
    assert sample["current"] == base
    left, top, right, bottom = query["bounds"]
    past = np.frombuffer(sample["past"][2], dtype=np.uint8).reshape(12, 36, 3)
    return bool(past[top:bottom, left:right].any())


def study():
    report = {}
    histories = [history(i) for i in (0, 1)]
    assert histories[0][0] == histories[1][0]
    queries = [query for _, query in histories]
    for arm in ("masked", "feedback", "swapped", "fixed", "overlap"):
        hits = errors = 0
        for familiar, query in enumerate(queries):
            focus = {"masked": None, "feedback": query, "swapped": queries[1-familiar],
                     "fixed": queries[0], "overlap": query}[arm]
            for seed in range(32):
                active = seed % 2
                answer = window(seed, active, query, focus, query["tile"] if arm == "overlap" else 2)
                truth = active == query["tile"]
                hits += int(answer and truth)
                errors += int(answer and not truth)
        report[arm] = dict(hits=hits, misses=32-hits, false_alarms=errors, correct_absences=32-errors)
    return dict(tick=histories[0][0], queries=queries, results=report)



if __name__ == "__main__":
    print(json.dumps(study(), indent=2))
