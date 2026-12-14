"""Reboot an empty disposable firmware guest without reinstalling its state."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import windows_vm


def exercise(prefix):
    with TemporaryDirectory() as root:
        state = Path(root)/"guest"
        windows_vm.run(prefix, state, None, 10)
        names = ("disk.qcow2", "vars.fd", "tpm2-00.permall")
        ids = [(state/n).stat().st_ino for n in names]
        real_command = windows_vm.command
        seen = 0

        def finish(stream, name, **args):
            nonlocal seen
            response = real_command(stream, name, **args)
            if name == "screendump":
                seen += 1
                if seen == 2:
                    real_command(stream, "quit")
            return response

        with patch.object(windows_vm, "command", finish):
            windows_vm.run(prefix, state, None, 10, resume=True)
        assert seen == 2
        assert ids[:2] == [(state/n).stat().st_ino for n in names[:2]]
        assert (state/names[2]).stat().st_size > 0
        print("Reused disk and NVRAM, TPM state present")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prefix", type=Path, default=Path("/usr"))
    exercise(parser.parse_args().prefix.resolve())
