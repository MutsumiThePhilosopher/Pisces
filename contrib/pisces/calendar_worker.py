"""A simulation participant can only quote lateness and settle its own check."""

from contextlib import closing
import json
from pathlib import Path
import sys

from independent import CalendarRound
from ledger import Ledger


def main():
    if Path("/workspace").exists() or Path("/peer").exists():
        raise RuntimeError("unexpected host or peer mount")
    interfaces = Path("/proc/self/net/dev").read_text().splitlines()[2:]
    if any(line.split(":")[0].strip() != "lo" for line in interfaces):
        raise RuntimeError("unexpected network interface")
    allowed = {"calendar.db", "calendar.db-wal", "calendar.db-shm", "calendar.db-journal"}
    if any(p.is_symlink() or not p.is_file() or p.name not in allowed for p in Path("/state").iterdir()):
        raise RuntimeError("unexpected calendar files")
    ledger = Ledger("/state/calendar.db")
    with closing(ledger.db):
        participant = CalendarRound(ledger)
        for line in sys.stdin:
            op, now = json.loads(line)
            if type(now) is not int or op not in ("offer", "check"):
                raise ValueError("invalid request")
            reply = participant.offer(now) if op == "offer" else participant.check(now)
            print(json.dumps(reply), flush=True)


if __name__ == "__main__":
    main()
