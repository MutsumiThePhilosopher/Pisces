"""Cross-desktop cue replay through the guest frame and incremental WAV readers."""

from hashlib import sha256
import json
from pathlib import Path
import tempfile
import wave

import numpy as np
from PIL import Image

from sound_memory import RATE, SoundMemory
from sound_replay import load
from sound_transfer import pack, unpack
from vm_senses import GuestAudio, GuestView


def trial(folder, sounds, bank, swap=False, cold=False):
    view = GuestView()
    audio = GuestAudio(None if cold else unpack(bank, sha256(bank).hexdigest()))
    wav, screen = folder/"sample.wav", folder/"screen.ppm"
    with wave.open(str(wav), "wb") as stream:
        stream.setparams((1, 2, RATE, 0, "NONE", ""))
        stream.writeframes(bytes(2*RATE))
    frame = np.zeros((96,160,3), np.uint8)
    Image.fromarray(frame).save(screen)
    view.sample(screen, audio, wav, 0)
    rows = []
    rng = np.random.default_rng(128)
    sequence = list(map(int, rng.permutation([0,1]*6))) + [0,1,2,0,1]
    for step, cue in enumerate(sequence, 1):
        sound = sounds[cue] * rng.uniform(.45,.9)
        block = np.pad(sound, (6400, 2*RATE-6400-len(sound)))
        with wav.open("ab") as stream:
            stream.write((block.clip(-1,1)*32767).astype("<i2").tobytes())
        # A larger flashing region competes with every cue.
        frame[33:47,65:79] ^= 255
        location = None
        if cue < 2 and step != 16:
            location = 16 if cue ^ swap == 0 else 128
            if step == 17:
                location = 144-location
            frame[68:74,location+4:location+10] ^= 255
        Image.fromarray(frame).save(screen)
        observation = view.sample(screen, audio, wav, step*2)
        event, = observation["audio"]
        focus = observation["sound_focus"]
        rows.append(dict(step=step, cue=cue, local=event["cluster"], reference=event.get("reference"),
                         target=location, suggested=focus["bounds"][0] if focus else None,
                         verified=focus["changed"] if focus else None))
    return rows


def study():
    sounds = [load(n) for n in ("message-new-instant","complete","bell")]
    source = SoundMemory(.94)
    for sample in sounds[:2]:
        for gain in (.5,.7,.9):
            source.hear(np.pad(sample*gain, (4800,4800)), learn=True)
    source.outcomes[0] = [(.9,.1)]*10
    bank = pack(source, [1,0])
    with tempfile.TemporaryDirectory() as folder:
        return {name: trial(Path(folder), sounds, bank, swap, cold)
                for name, swap, cold in (("fresh",False,True), ("transfer",False,False),
                                          ("swapped",True,False))}


if __name__ == "__main__":
    print(json.dumps(study(), indent=2))
