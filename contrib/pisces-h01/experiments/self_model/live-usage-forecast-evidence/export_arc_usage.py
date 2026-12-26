"""Reduce one previously settled synthetic Flash window to numeric evidence."""
import json
from pathlib import Path


ROOT = Path("/var/lib/pisces-h01/synthetic")
CALLS = 180


def read(path):
    return json.loads(path.read_bytes())


def indexed(rows, key):
    result = {}
    for row in rows:
        ident = row[key]
        if ident in result:
            raise ValueError("duplicate receipt binding")
        result[ident] = row
    return result


def export(folder):
    contract = read(folder / "contract.json")
    report = read(folder / "report.json")
    reserve = sorted((read(p) for p in folder.glob("reserve-*")), key=lambda row: row["number"])
    dispatch = indexed((read(p) for p in folder.glob("dispatch-*")), "unit")
    outer = indexed((read(p) for p in folder.glob("outcome-*")), "unit")
    expected = {r["unit"] for r in reserve}
    assert len(expected)==len(reserve)==CALLS and expected==dispatch.keys()==outer.keys()
    assert contract["live"] is True and report["external_completed"]==CALLS
    life, presentation, terminal = [], [], []
    for line in (folder / "autonomy.jsonl").read_bytes().splitlines():
        row = json.loads(line)
        assert row["grant"]==contract["grant"]
        kind = row["kind"]
        if kind in ("runtime.opened","runtime.closed","runtime.stopped"):
            life.append(row)
        if kind in ("input.presented", "compute.terminal"):
            entries = presentation if kind=="input.presented" else terminal
            entries.extend(row["details"]["units"])
    assert [row["kind"] for row in life]==["runtime.opened","runtime.closed","runtime.stopped"]
    stop = life[-1]["details"]
    assert stop["pending"]==[] and stop["used"]==CALLS and stop["remaining"]==0
    shown, closed = indexed(presentation, "request"), indexed(terminal, "request")
    assert shown.keys()==closed.keys()==expected
    assert [r["unit"] for r in reserve]==[r["request"] for r in presentation]
    rows = []
    for number, hold in enumerate(reserve, 1):
        ident = hold["unit"]
        service, unit, shown_once = outer[ident], closed[ident], shown[ident]
        receipt = unit["receipt"]
        assert hold["number"]==service["number"]==number and hold["hold"]==service["hold"]==163840
        assert receipt["usage"]==service["usage"] and service["http"]==200 and service["status"]=="terminal"
        assert shown_once["thread"]==unit["thread"] and shown_once["role"]==unit["role"]=="monolith"
        assert shown_once["provider"]==unit["provider"]=="deepseek" and unit["accounting"]=="known"
        rows.append(dict(ordinal=number, role=unit["role"], provider=unit["provider"], model=receipt["model"],
                         mode="tools", effort=service["request_effort"], receive=4096, matched=True,
                         output=receipt["usage"]["out_tok"], finish=service["finish"],
                         completed=unit["state"]==receipt["state"]=="completed",
                         remote_end=receipt["remote_end"], harness_end=receipt["harness_end"]))
    return rows


if __name__=="__main__":
    folder, = (p.parent for p in ROOT.glob("*/contract.json") if read(p)["live"] is True
               and len(tuple(p.parent.glob("dispatch-*")))==CALLS)
    for row in export(folder):
        print(json.dumps(row, sort_keys=True))
