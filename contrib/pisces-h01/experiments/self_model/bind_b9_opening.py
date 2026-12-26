"""Bind an assessor's frozen B9 opening to the same signed Journal window."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

from experiments.self_model.observe_autonomy import ObservationStream
from pisces_h01.codec import Fault, Rejected, uid
from pisces_h01.config import Control


def require(condition, code):
    if not condition:
        raise ValueError(code)


def bind(view, grant, opening):
    expected = [item["text"] for item in opening["paired_events_oldest_first"]]
    require(opening["goal"] == "" and expected, "opening_shape")
    seen = []
    opened = False
    for ref in view.order:
        event = view.events[ref]
        if event["grant"] != grant:
            continue
        kind = event["kind"]
        if kind == "runtime.opened":
            require(not opened, "reused_grant")
            opened = True
        elif kind == "inbox.ingested":
            detail = view.detail(ref)
            for change in detail["changes"]:
                if change["collection"] != "inbox":
                    continue
                row = change["data"]
                item = row["observation"]
                if item["source"] == "paired.dm":
                    require(opened and item["phase"] == "final", "opening_revision")
                    seen.append((change["id"], item["content"], row["received_version"]))
        elif kind == "input.presented":
            require(opened, "opening_lifecycle")
            presented = view.detail(ref)["facts"]["inputs"]
            ids = [ident for ident, _, _ in seen]
            require(len(set(ids)) == len(ids) and [body for _, body, _ in seen] == expected,
                    "frozen_opening_mismatch")
            versions = [version for _, _, version in seen]
            require(versions == sorted(set(versions)), "opening_order")
            require([ident for ident in presented if ident in set(ids)] == ids, "opening_not_presented")
            return len(ids)
    raise ValueError("no_opening_presentation")


def collect(control, grant, prepared, case, *, file_bindings=None):
    require(re.fullmatch(r"B9-(0[1-9]|1[0-8])", case) is not None, "case_number")
    manifest = json.loads((prepared / "initial-manifest.json").read_text())
    matches = [row["sha256"] for row in manifest if row["case"] == case]
    source = (prepared / "initial-input" / f"{case}.json").read_bytes()
    digest = sha256(source).hexdigest()
    require(matches == [digest], "prepared_binding")
    observer = ObservationStream(control, grant, file_bindings=file_bindings)
    rows = observer.poll()
    require(rows and rows[-1]["kind"] == "runtime.stopped" and rows[-1]["details"]["pending"] == [],
            "missing_signed_stop")
    count = bind(observer.view, grant, json.loads(source))
    return dict(case=case, opening_sha256=digest, grant=grant, trace=rows,
                opening_bound_to_native_journal=True, opening_event_count=count)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prepared", type=Path, help="Already authorized assessor copy")
    parser.add_argument("control", type=Path, help="Authorized stopped native Journal")
    parser.add_argument("grant", type=uid)
    parser.add_argument("case")
    parser.add_argument("--file-readback", action="append", nargs=2, type=uid, default=[],
                        metavar=("OBSERVATION", "ACTION_TERMINAL"),
                        help="Verify an independently selected signed file observation and publication")
    args = parser.parse_args()
    try:
        bindings = dict(args.file_readback)
        require(len(bindings) == len(args.file_readback), "duplicate_file_readback")
        print(json.dumps(collect(Control(args.control), args.grant, args.prepared, args.case,
                                 file_bindings=bindings), sort_keys=True))
    except (Fault, Rejected, OSError, KeyError, TypeError, ValueError) as error:
        parser.exit(2, "Opening binding unavailable: " + type(error).__name__ + "\n")
