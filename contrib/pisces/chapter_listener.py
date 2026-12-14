"""Read one anonymous PCM stream or one stream of reference words and then exit."""
import base64
import json
from pathlib import Path
import resource
import socket
import sys
import time

import numpy as np

from chapter_memory import Embeddings, Listener

RATE = 16000


def pieces(stream):
    """Limit buffering to 28 seconds, cutting near a quieter 160 ms interval."""
    limit, step = 28*RATE*2, 2*RATE//50
    carry = b""
    while True:
        block = carry+stream.read(limit-len(carry))
        if len(block)%2:
            raise ValueError("incomplete sample")
        if not block:
            return
        if len(block) < limit:
            yield np.frombuffer(block, "<i2").astype(np.float32)/32768
            return
        region = np.frombuffer(block, "<i2", offset=20*RATE*2).astype(np.float32)
        energy = (region.reshape(-1, step//2)**2).mean(1)
        quiet = np.convolve(energy, np.ones(8), "valid")
        end = 20*RATE*2+(int(quiet.argmin())+4)*step
        carry = block[end:]
        yield np.frombuffer(block[:end], "<i2").astype(np.float32)/32768


class Speech:
    def __init__(self):
        import torch
        from transformers import WhisperForConditionalGeneration, WhisperProcessor
        self.torch = torch
        self.processor = WhisperProcessor.from_pretrained("/speech", local_files_only=True)
        self.model = WhisperForConditionalGeneration.from_pretrained(
            "/speech", local_files_only=True, use_safetensors=True).eval()

    def __call__(self, signal):
        with self.torch.inference_mode():
            batch = self.processor(signal, sampling_rate=RATE, return_tensors="pt", return_attention_mask=True)
            generated = self.model.generate(**batch, num_beams=1, do_sample=False, max_new_tokens=192)
            text, = self.processor.batch_decode(generated, skip_special_tokens=True)
            return text


def main(mode):
    import torch
    start = time.process_time_ns()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(987)
    interfaces = [name for _, name in socket.if_nameindex()]
    visible = [p for p in ("/workspace", "/answers", "/questions", "/audio", "/transcript") if Path(p).exists()]
    if interfaces != ["lo"] or visible:
        raise RuntimeError("listener must run in a separate namespace")
    listener = Listener(Embeddings("/semantic"))
    speech = Speech() if mode == "audio" else None
    initialized = time.process_time_ns()
    frames = blocks = 0
    if mode == "audio":
        for signal in pieces(sys.stdin.buffer):
            frames += len(signal)
            blocks += 1
            text = speech(signal)
            signal.fill(0)
            listener.push(text)
            del signal, text
    elif mode == "reference":
        for line in sys.stdin:
            listener.push(line)
    else:
        raise ValueError("invalid mode")
    states = listener.finish()
    result = dict(mode=mode, scope=interfaces, visible=visible, words=listener.seen,
                  states={key: base64.b64encode(x).decode() for key, x in states.items()},
                  blocks=blocks, frames=frames, windows=listener.count,
                  setup_ms=(initialized-start)//1000000,
                  encode_ms=(time.process_time_ns()-initialized)//1000000,
                  peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    print(json.dumps(result, separators=(",", ":")))


if __name__ == "__main__":
    main(sys.argv[1])
