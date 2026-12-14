"""Six previously unused combinations. No viewer or learner is required to record them."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

BASE = Path(__file__).resolve().parent


def collect(folder, usr, books):
    folder.mkdir(mode=0o700)
    protocol = (BASE/"panel_protocol.json").read_bytes()
    (folder/"protocol.json").write_bytes(protocol)
    for seed, book, lang, names, flags in json.loads(protocol):
        subprocess.run([sys.executable, BASE/"panel_scene.py", folder/str(seed), usr, books/(book+".s16"),
                        str(seed), "--lang", lang, "--names", *names, *("--"+s for s in flags)], check=True)
        print(seed, "recorded", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("folder", "usr", "books"):
        parser.add_argument(arg, type=Path)
    collect(**vars(parser.parse_args()))
