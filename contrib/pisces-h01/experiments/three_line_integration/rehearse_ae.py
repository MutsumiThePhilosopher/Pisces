"""Run one v1 regression group using its original inventory and output format."""

import os
from pathlib import Path
import runpy
import subprocess
from unittest.mock import patch


def main():
    temporary = os.environ.get("PISCES_TEST_TMPDIR")
    if temporary is None:
        runpy.run_module("experiments.cd.run_ae_updated_candidate", run_name="__main__")
        return
    directory = Path(temporary).resolve(strict=True)
    if not directory.is_dir():
        raise ValueError("PISCES_TEST_TMPDIR must be an existing isolated directory")
    invoke = subprocess.run

    def run_in_isolation(*args, env, **kwargs):
        return invoke(*args, env=dict(env, TMPDIR=str(directory)), **kwargs)

    with patch.object(subprocess, "run", run_in_isolation):
        runpy.run_module("experiments.cd.run_ae_updated_candidate", run_name="__main__")


if __name__ == "__main__":
    main()
