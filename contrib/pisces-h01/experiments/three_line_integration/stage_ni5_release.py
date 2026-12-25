"""Stage the pinned public NI-5 release in a clean, explicit Git checkout."""
import argparse
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
import subprocess
from zipfile import ZipFile


def stage(archive, checkout, revision):
    checkout = checkout.resolve(strict=True)
    lock = json.loads(Path(__file__).with_name("SUSTAINED-INPUTS.json").read_text())
    expected = lock["third_line"]["local_public_replay_archive_sha256"]
    if sha256(archive.read_bytes()).hexdigest() != expected:
        raise ValueError("NI-5 bundle does not match the locked public release")

    def git(*args):
        return subprocess.check_output(["git", "-C", str(checkout), *args], text=True).strip()

    if git("rev-parse", "HEAD") != revision or git("diff", "HEAD", "--name-only"):
        raise ValueError("Check out the exact requested commit with clean tracked files")

    files = []
    with ZipFile(archive) as pack:
        for line in pack.read("SHA256SUMS").decode().splitlines():
            checksum, member = line.split("  ", 1)
            relative = PurePosixPath(member)
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError(f"Invalid member: {member}")
            data = pack.read(member)
            if sha256(data).hexdigest() != checksum:
                raise ValueError(f"Digest mismatch: {member}")
            if relative.parts[0] != "overlay":
                continue
            if relative.parts[1:3] != ("nc", "ni"):
                raise ValueError(f"Unexpected overlay path: {member}")
            dest = checkout.joinpath(*relative.parts[1:])
            if not dest.resolve().is_relative_to(checkout) or dest.is_symlink():
                raise ValueError(f"Invalid checkout path: {dest}")
            if dest.exists():
                if dest.read_bytes() != data:
                    raise ValueError(f"Existing file differs from the release: {dest}")
            else:
                files.append((dest, data))
    for dest, data in files:
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open("xb") as stream:
            stream.write(data)
    return len(files)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("checkout", type=Path)
    parser.add_argument("revision", help="Full commit ID of the checkout")
    args = parser.parse_args()
    print(f"Staged {stage(args.archive, args.checkout, args.revision)} verified public release files")
