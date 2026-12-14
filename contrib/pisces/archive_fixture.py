"""Some comparisons require local reference files that are never part of the source release."""

from pathlib import Path
import unittest


def needs_fixture(*names):
    folder = Path(__file__).with_name("evidence")
    missing = [name for name in names if not (folder / name).exists()]
    return unittest.skipIf(bool(missing), "needs local reference data: " + ", ".join(missing))
