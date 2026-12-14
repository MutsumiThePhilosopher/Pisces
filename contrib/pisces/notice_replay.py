"""Run decoupled online policies over one frozen local desktop recording."""
import json
from pathlib import Path
import sys

from notice_score import replay
from persistent_focus import PersistentFocus
from revisit_focus import RevisitFocus


def run(folder):
    return replay(folder, dict(persistence=PersistentFocus(), current=RevisitFocus(history=False),
                               rates=RevisitFocus(revisit=False, study=False),
                               no_study=RevisitFocus(study=False), review=RevisitFocus()))


if __name__ == "__main__":
    print(json.dumps(run(Path(sys.argv[1])), indent=2))
