"""No examiner traces or application metadata. Consume one frame and its audio at a time."""
from contextlib import closing
import json
from pathlib import Path
import socket
import sys
import zlib

import numpy as np

from audible_focus import HeardLocation, OpenEars
from resident_reader import Reader
from contrast_strip import strip


def view(reader, frame, bbox, normalize=True):
    if not bbox:
        return None
    x0, y0, x1, y1 = bbox
    patch = frame[y0:y1, x0:x1].copy()
    word, confidence = reader.read(strip(patch), scale=2) if normalize else reader.read(patch, scale=3)
    return dict(bounds=bbox, text=word, confidence=confidence)


def main():
    if ([name for _, name in socket.if_nameindex()] != ["lo"] or Path("/workspace").exists()
            or Path("/usr/share/sounds/freedesktop").exists()):
        raise RuntimeError("worker scope changed")
    inp = sys.stdin.buffer
    shape, language = json.loads(inp.readline())
    previous = np.zeros(shape, dtype=np.uint8)
    ears = OpenEars()
    actual, swapped = HeardLocation(), HeardLocation()
    with closing(Reader(language)) as reader, closing(Reader(language)) as raw_reader:
        for header in iter(inp.readline, b""):
            stamp, audio_bytes, image_bytes = json.loads(header)
            raw = inp.read(audio_bytes)
            if len(raw) != audio_bytes or audio_bytes%640:
                raise ValueError("bad audio frame")
            for i in range(0, audio_bytes, 640):
                for at, key, source in ears.hear(raw[i:i+640]):
                    actual.cue(at, key, source)
                    swapped.cue(at, key, source, intervention="exchange")
            if ears.at != stamp:
                raise ValueError("clock disagreement")
            delta = np.frombuffer(zlib.decompress(inp.read(image_bytes)), np.uint8).reshape(shape)
            frame = np.bitwise_xor(previous, delta)
            previous = frame
            records = []
            cache = {}
            for row, other in zip(actual.see(stamp, frame), swapped.see(stamp, frame), strict=True):
                if (row["key"], row["at"]) != (other["key"], other["at"]):
                    raise RuntimeError("unmatched opportunity")
                # Each arm can read at most one patch. The cache is reset on
                # every new frame. It can never direct a future choice.
                boxes = dict(expected=row["guess"], corroborated=row["guess"] if row["checked"] else None,
                             swapped=other["guess"] if other["checked"] else None, change=row["visual"])
                result = {}
                for name, box in boxes.items():
                    if box and tuple(box) not in cache:
                        cache[tuple(box)] = view(reader, frame, box)
                    result[name] = cache[tuple(box)] if box else None
                # One independent no-cleanup control at the same position and time.
                result["unprocessed"] = view(raw_reader, frame, boxes["corroborated"], False)
                records.append(dict(at=row["at"], key=row["key"], source=row["source"], decided=stamp,
                                    support=row["support"], exchanged=other["guess"], variants=result))
            print(json.dumps(records, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
