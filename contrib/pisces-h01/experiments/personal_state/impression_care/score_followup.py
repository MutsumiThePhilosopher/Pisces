"""Use the original frozen scoring function on the frozen follow-up truth."""
import argparse
import json
from pathlib import Path

from .score import ROOT, score


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("trace", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    results = score([json.loads(line) for line in args.trace.read_text().splitlines()],
                    json.loads((ROOT / "followup" / "EXPECTED.json").read_text()))
    args.out.write_text(json.dumps(results, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    raise SystemExit(results["verdict"] != "PASS")
