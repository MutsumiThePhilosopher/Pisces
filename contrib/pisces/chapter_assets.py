"""Fetch or verify the frozen public material used by the chapter experiment."""
import argparse
from hashlib import file_digest
from pathlib import Path
import subprocess
from tempfile import NamedTemporaryFile

from chapter_source import SPEC


def url(path):
    if path.as_posix() == "test-clean.tar.gz":
        return SPEC["archive"]
    pack, name = path.parts
    repo, rev = SPEC[{"whisper": "speech_model", "semantic": "language_model"}[pack]].split("@")
    return f"https://huggingface.co/{repo}/resolve/{rev}/{name}"


def verify(name, expected):
    with name.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"unexpected digest {name.name}")


def prepare(root, fetch=False):
    inventory = Path(__file__).parent/"evidence/chapter-models.sha256"
    for record in inventory.read_text().splitlines():
        digest, path = record.split()
        dest = root/path
        if not dest.exists() and fetch:
            dest.parent.mkdir(exist_ok=True, mode=0o700, parents=True)
            with NamedTemporaryFile(dir=dest.parent) as f:
                subprocess.run(["curl", "-fsSL", "--max-time", "500", "--connect-timeout", "15",
                                "--proto", "=https", "--proto-redir", "=https", "--retry", "2",
                                "-o", f.name, url(Path(path))], check=True)
                verify(Path(f.name), digest)
                dest.hardlink_to(f.name)
        verify(dest, digest)
        print("verified", path, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--fetch", action="store_true", help="download missing public files over HTTPS")
    prepare(**vars(parser.parse_args()))
