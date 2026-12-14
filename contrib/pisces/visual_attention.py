"""Select a limited number of image regions before reading any text."""

from io import BytesIO
import subprocess

import numpy as np
from PIL import Image

from document_exploration import feature


def focus(current, previous, model):
    """Three independent bids for attention. No page metadata or action vocabulary."""
    h, w, _ = current.shape
    positions = [(x, y) for y in range(8, h-7, 8) for x in range(8, w-7, 8)]
    feature_matrix = feature(current, positions)
    values = np.array([tree.predict(feature_matrix) for tree in model.estimators_])
    index = int(np.argmax(values.mean(axis=0)))
    px, py = positions[index]
    boxes = []
    if previous is not None and previous.shape == current.shape:
        diff = np.max(np.abs(current.astype(np.int16) - previous), axis=2)
        if np.count_nonzero(diff) and np.count_nonzero(diff) < h*w*.35:
            rows, cols = np.nonzero(diff)
            x, y = int(np.median(cols)), int(np.median(rows))
            boxes.append(("change", x, y, 290, 84))
    boxes.append(("predicted_effect", px, py, 220, 84))
    # Seek spatial variation at a larger scale, independently of action history.
    intensity = current.astype(float).mean(axis=2)
    edge = np.abs(np.diff(intensity, axis=1))
    candidates = [(edge[y:y+148, x:x+360].mean(), x+180, y+74)
                  for y in range(0, h-147, 24) for x in range(0, w-359, 40)]
    if candidates:
        _, x, y = max(candidates)
        boxes.append(("detail", x, y, 360, 148))
    packets = []
    for source, x, y, width, height in boxes:
        left = max(0, min(w-width, x-width//2))
        top = max(0, min(h-height, y-height//2))
        bounds = [left, top, min(w,left+width), min(h,top+height)]
        packet = {"source": source, "bounds": bounds,
                  "pixels": current[top:bounds[3], left:bounds[2]].copy()}
        if source == "predicted_effect":
            packet.update(point=[x, y], prediction=float(values[:, index].mean()),
                          tree_spread=float(values[:, index].std()))
        packets.append(packet)
    return packets


def read_regions(packets, *, language="eng"):
    """A downstream OCR consumer. Only selected image patches reach it."""
    if language not in ("eng", "chi_sim"):
        raise ValueError("unsupported offline reader")
    for packet in packets:
        image = Image.fromarray(packet["pixels"])
        stream = BytesIO()
        image.resize((2*image.width, 2*image.height)).save(stream, format="PNG")
        answer = subprocess.run(["tesseract", "stdin", "stdout", "-l", language, "--psm", "6"],
                                input=stream.getvalue(), capture_output=True, check=True, timeout=8)
        yield {**{k: v for k, v in packet.items() if k != "pixels"},
               "text": answer.stdout.decode().strip()}
