"""Cross-check the current candidate with the previously rebuilt peer audit."""
import argparse
import json
from pathlib import Path
import subprocess
import sys


CURRENT = "23b723a4ab7ee13ab2df1f9bded7c56ebce611fb"
PEER = "74f8bfe8dd40fb73d1c32b0f1e25b7a5cdc7b92a"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("peer_package", type=Path)
    parser.add_argument("peer_replay", type=Path)
    parser.add_argument("current_replay_root", type=Path)
    args = parser.parse_args()

    sys.path.insert(0, str(args.peer_package.resolve()))
    from check import normalized, validate_owner_cases

    root = args.current_replay_root
    checkout = root / "checkout"
    phase = checkout / "nc/ni"
    fixture = phase / "fixtures/NI5-fixed-public-examples.json"
    row = json.loads((phase / "PREREG/NI5-native-preview.json").read_text())["row_index"]
    output = root / "current"
    stage = json.loads((root / "runtime-stage.json").read_text())
    plan = json.loads((root / "audit/PREREG/NI5-Integration-Audit.json").read_text())
    revision, tree = subprocess.check_output(
        ["git", "-C", str(checkout), "rev-parse", "HEAD", "HEAD^{tree}"], text=True
    ).splitlines()
    assert revision == plan["candidate"] == stage["candidate"] == CURRENT
    assert tree == plan["tree"] == stage["tree"]

    before = args.peer_replay / "audit.json"
    audit = validate_owner_cases(output / "audit.json", before, fixture, row)
    assert audit["candidate"] == revision and json.loads(before.read_text())["candidate"] == PEER
    joint = normalized(output, fixture, row)
    assert joint == normalized(args.peer_replay, fixture, row)
    record = dict(runtime=revision, tree=tree, peer_runtime=PEER, fixed_probabilities=576,
                  async_cases=len(audit["cases"]), same_loop_cases=len(joint["cases"]),
                  independent_effects=joint["host_presentations"], same_loop=joint, status="PASS")
    print(json.dumps(record, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
