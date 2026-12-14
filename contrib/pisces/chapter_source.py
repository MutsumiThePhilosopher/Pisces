"""Prepare the examiner's eight fixed LibriSpeech excerpts. No archive paths extracted."""
import hashlib
import json
from pathlib import Path
import re
import sys
import tarfile

SPEC = json.loads(Path(__file__).with_name("chapter_sources.json").read_bytes())
ARCHIVE_HASH = "39fde525e59672dc6d1551919b1478f724438a95aa55f874b576be21967e6c23"


def prepare(source, root, *, selected=None):
    import soundfile as sf
    with source.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != ARCHIVE_HASH:
            raise ValueError("unexpected archive")
    root.mkdir(mode=0o700)
    chapters = SPEC["development"]+SPEC["holdout"] if selected is None else selected
    if len(set(chapters)) != len(chapters) or not all(re.fullmatch(r"[0-9]+-[0-9]+", key) for key in chapters):
        raise ValueError("expected distinct numeric LibriSpeech identifiers")
    for key in chapters:
        (root/key).mkdir(mode=0o700)
    info = {}
    with tarfile.open(source, "r|gz") as book:
        for member in book:
            name = member.name
            if name == "LibriSpeech/CHAPTERS.TXT":
                for row in book.extractfile(member).read().decode().splitlines():
                    if "test-clean" in row and not row.startswith(";"):
                        cols = [v.strip() for v in row.split("|")]
                        key = cols[1]+"-"+cols[0]
                        if key in chapters:
                            info[key] = dict(book=cols[7], chapter=cols[6])
                continue
            if not member.isfile():
                continue
            matched = re.fullmatch(r"LibriSpeech/test-clean/(\d+)/(\d+)/\1-\2(-\d{4}\.flac|\.trans\.txt)", name)
            if not matched:
                continue
            speaker, chapter, suffix = matched.groups()
            key = f"{speaker}-{chapter}"
            if key not in chapters:
                continue
            if member.size > 2**22:
                raise ValueError("unexpected excerpt length")
            filename = "words.txt" if suffix.startswith(".") else suffix[1:]
            with (root/key/filename).open("xb") as dest:
                dest.write(book.extractfile(member).read())
    for key in chapters:
        folder = root/key
        recordings = sorted(folder.glob("*.flac"))
        labels = (folder/"words.txt").read_text().splitlines()
        digest = hashlib.sha256()
        frames = 0
        for index, (path, label) in enumerate(zip(recordings, labels, strict=True)):
            if path.name != f"{index:04}.flac" or label.split()[0] != f"{key}-{index:04}":
                raise ValueError("non-contiguous sequence")
            wire = sf.info(path)
            if (wire.channels, wire.samplerate) != (1, 16000):
                raise ValueError("unexpected recording format")
            frames += wire.frames
            digest.update(path.read_bytes())
        info[key].update(frames=frames, clips=len(labels), seconds=round(frames/16000, 3),
                         words=sum(len(s.split())-1 for s in labels),
                         parts_sha256=digest.hexdigest(),
                         reference_sha256=hashlib.sha256((folder/"words.txt").read_bytes()).hexdigest())
    return dict(attribution=SPEC["source"], original=ARCHIVE_HASH, chapters=info)


if __name__ == "__main__":
    print(json.dumps(prepare(Path(sys.argv[1]), Path(sys.argv[2])), indent=2))
