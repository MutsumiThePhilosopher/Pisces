"""Make native fixture imports independent of experiment collection order."""
import sys
from pathlib import Path

project = Path(__file__).resolve().parents[2]
for path in (project, project / "tests"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
