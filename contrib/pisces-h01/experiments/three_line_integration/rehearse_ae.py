"""Run one v2 regression group using its original inventory and output format."""

import os
from pathlib import Path
import runpy
import subprocess
import sys
from unittest.mock import patch


FOLLOWUPS = ("a-edit", "b-late-proof", "d-recertification", "source-feedback")


def module_for(group):
    if group == "e-sensing":
        return "experiments.cd.run_ae_sensing"
    if group in FOLLOWUPS:
        return "experiments.cd.run_ae_followups"
    return "experiments.cd.run_ae_updated_candidate"


def main():
    runner = module_for(sys.argv[1] if len(sys.argv) > 1 else None)
    temporary = os.environ.get("PISCES_TEST_TMPDIR")
    if temporary is None:
        runpy.run_module(runner, run_name="__main__")
        return
    directory = Path(temporary).resolve(strict=True)
    if not directory.is_dir():
        raise ValueError("PISCES_TEST_TMPDIR must be an existing isolated directory")
    invoke = subprocess.run

    def run_in_isolation(*args, env, **kwargs):
        return invoke(*args, env=dict(env, TMPDIR=str(directory)), **kwargs)

    with patch.object(subprocess, "run", run_in_isolation):
        runpy.run_module(runner, run_name="__main__")


if __name__ == "__main__":
    main()
