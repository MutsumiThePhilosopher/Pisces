"""Run the frozen fully dormant panel through the original native fixture."""
import argparse
import json
from pathlib import Path
import resource
import time
import traceback

from ..run import ARMS, Experiment

ROOT = Path(__file__).parent
FAULTS = ("disabled", "restart", "revoke", "withdraw", "refuse", "wrong")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--development", action="store_true")
    parser.add_argument("--faults", action="store_true")
    args = parser.parse_args()
    args.out.mkdir()
    inputs = json.loads((ROOT / "WORLDS.json").read_text())
    worlds = inputs["development" if args.development else "confirmation"]
    trials = ([(worlds[0], "a", "full", fault) for fault in FAULTS] if args.faults else
              [(world, branch, arm, None) for arm in ((args.arm,) if args.arm else ARMS)
               for world in worlds for branch in "ab"])
    start, cpu_start = time.monotonic(), time.process_time()
    errors = 0
    with (args.out / "trace.jsonl").open("w") as output:
        for world, branch, arm, fault in trials:
            case = Experiment()
            try:
                case.setUp()
                row = case.trial(world, branch, arm, inputs, fault, idle=True)
            except Exception:
                errors += 1
                row = dict(world=world["id"], branch=branch, arm=arm, fault=fault,
                           error=traceback.format_exc())
            finally:
                case.doCleanups()
            print(json.dumps(row, ensure_ascii=False, sort_keys=True), file=output, flush=True)
            print(world["id"], branch, arm, fault or "", "error" if "error" in row else "ok", flush=True)
    child = resource.getrusage(resource.RUSAGE_CHILDREN)
    (args.out / "resources.json").write_text(json.dumps(dict(trials=len(trials), errors=errors,
        wall_seconds=time.monotonic() - start, cpu_seconds=time.process_time() - cpu_start,
        child_cpu_seconds=child.ru_utime + child.ru_stime, external_calls=0,
        peak_child_rss_kib=child.ru_maxrss), indent=2) + "\n")
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
